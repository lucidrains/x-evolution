from __future__ import annotations

from collections.abc import Callable
from functools import partial
from math import ceil
from pathlib import Path
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn.functional as F
from accelerate import Accelerator
from beartype import beartype
from beartype.door import is_bearable
from einops import pack
from torch import Tensor, arange, randint, stack, tensor
from torch.nn import Module, ModuleList, Parameter, ParameterList
from torch.optim import SGD, Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch_einops_utils import pack_with_inverse
from tqdm import tqdm

from x_evolution.noisable import Noisable, with_seed

# constants

MAX_SEED_VALUE = 2 ** 32

# helper functions

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def identity(t):
    return t

def divisible_by(num, den):
    return (num % den) == 0

def accum_grad_(t, value):
    if not exists(t.grad):
        t.grad = value.clone()
    else:
        t.grad.add_(value)

def to_float(reward):
    if isinstance(reward, Tensor):
        return reward.mean().item()

    return float(reward)

def resolve_rewards(rewards, scope, scope_names):
    # scalar, or one reward per scope as a dict, tuple, or list

    if isinstance(rewards, (dict, list, tuple)):
        assert exists(scope_names), 'environment returned one reward per scope, but no scopes were defined'

        if isinstance(rewards, dict):
            assert set(rewards) == set(scope_names), f'reward keys {list(rewards)} must match scope names {scope_names}'
            rewards = [rewards[name] for name in scope_names]
        else:
            assert len(rewards) == len(scope_names), f'environment returned {len(rewards)} rewards, expected one per scope {scope_names}'
            rewards = list(rewards)
    else:
        return to_float(rewards)

    if exists(scope):
        return to_float(rewards[scope_names.index(scope)])

    return [to_float(reward) for reward in rewards]

def resolve_params_to_names(params, param_to_name_index):
    if isinstance(params, Module):
        params = list(params.parameters())
    elif is_bearable(params, list[Module]):
        params = list(ModuleList(params).parameters())

    if is_bearable(params, list[Parameter]):
        return {param_to_name_index[param] for param in set(params)}

    return set(params)

# fitness weighting factors

def normalize(t, eps = 1e-6):
    return F.layer_norm(t, t.shape, eps = eps)

def centered_rank_normalize(fitnesses):
    dtype, n = fitnesses.dtype, fitnesses.numel()
    flat_fitnesses, inverse = pack_with_inverse(fitnesses, '*')
    ranks = flat_fitnesses.argsort().argsort().to(dtype = dtype)
    ranks = (ranks / (n - 1)) - 0.5
    return inverse(ranks)

FITNESS_WEIGHT_FACTORS = dict(
    normalize = normalize,
    centered_rank = centered_rank_normalize
)

FitnessWeightFactorType = Literal['normalize', 'centered_rank']

ParametersToOptimize = list[str] | Module | list[Module] | list[Parameter]

# base class

class EvolutionStrategy(Module):

    @property
    def device(self):
        return self.accelerate.device

    @property
    def is_distributed(self):
        return self.accelerate.num_processes > 1

    def wait_for_everyone(self):
        if not (self.is_distributed and dist.is_available() and dist.is_initialized()):
            return

        dist.barrier()

    @torch.no_grad()
    def sync_model_params_and_buffers_(self):
        if not (self.is_distributed and dist.is_available() and dist.is_initialized()):
            return

        for param in self.model.parameters():
            dist.broadcast(param, src = 0)

        for buffer in self.model.buffers():
            dist.broadcast(buffer, src = 0)

    def _resolve_params_to_names(self, params):
        return resolve_params_to_names(params, self._param_to_name_index)

    def print(self, *args, **kwargs):
        if not self.verbose:
            return

        return self.accelerate.print(*args, **kwargs)

    def checkpoint(self, filename = 'evolved.model'):
        if self.accelerate.is_main_process:
            self.checkpoint_folder.mkdir(parents = True, exist_ok = True)
            filepath = self.checkpoint_folder / f'{filename}.pt'
            torch.save(self.model.state_dict(), str(filepath))

        self.wait_for_everyone()

    @torch.no_grad()
    def snapshot_model_(self):
        return {name: value.detach().clone() for name, value in self.model.state_dict().items()}

    @torch.no_grad()
    def restore_model_(self, state):
        self.model.load_state_dict(state)

# class

class EvoStrategy(EvolutionStrategy):

    @beartype
    def __init__(
        self,
        model: Module | list[Module],
        *,
        environment: Callable[[Module], Any] | dict[str, Callable[[Module], Any]],  # reward function, or one per scope
        num_generations,
        noise_population_size = 30,
        learning_rate = 1e-3,
        mirror_sampling = True,
        params_to_optimize: dict[str, ParametersToOptimize] | ParametersToOptimize | None = None,
        noise_low_rank: int | None = None,
        noise_dtype: torch.dtype | None = None, # float16 / bfloat16 / int8 - int8 stochastically rounds the noise
        rollout_fixed_seed = True,
        noise_scale = 1e-2,  # the noise scaling during rollouts with environment, todo - figure out right value and make sure it can also be customized per parameter name through a dict
        learned_noise_scale = False,
        noise_scale_learning_rate = 1e-5,
        noise_scale_clamp_range: tuple[float, float] = (1e-3, 1e-1),
        use_optimizer = True,
        anchored_weight_decay_rate = 0.,  # Anchored Weight Decay (AWD) - pulls parameters toward their init snapshot
        optimizer_klass: type[Optimizer] | Callable | None = None,
        optimizer_kwargs: dict = dict(),
        use_sigma_optimizer = True,
        sigma_optimizer_klass: type[Optimizer] | Callable = partial(SGD, nesterov = True, momentum = 0.1),
        sigma_optimizer_kwargs: dict = dict(),
        use_scheduler = False,
        scheduler_klass: type[LRScheduler] | None = None,
        scheduler_kwargs: dict = dict(),
        use_sigma_scheduler = False,
        sigma_scheduler_klass: type[LRScheduler] | None = None,
        sigma_scheduler_kwargs: dict = dict(),
        transform_fitness: Callable = identity,
        fitness_to_weighted_factor: Callable[[Tensor], Tensor] | FitnessWeightFactorType = 'normalize',
        checkpoint_every = None,            # saving every number of generations
        checkpoint_path = './checkpoints',
        cpu = False,
        verbose = True,
        accelerator: Accelerator | None = None,
        accelerate_kwargs: dict = dict(),
        reject_generation_fitnesses_if: Callable[[Tensor], bool] | None = None,
        on_result: Callable | None = None,
        on_generation: Callable | None = None,
        sync_on_init = True
    ):
        super().__init__()
        self.verbose = verbose

        self.on_result = on_result
        self.on_generation = on_generation

        if not exists(accelerator):
            accelerator = Accelerator(cpu = cpu, **accelerate_kwargs)

        self.accelerate = accelerator

        # environment - a single reward function, or a dict of one per scope
        # a single environment can also return one reward per scope, as a dict, tuple, or list

        self.environment = environment
        self.environments = environment if isinstance(environment, dict) else None

        environments = list(self.environments.values()) if exists(self.environments) else [environment]

        if accelerator.is_main_process:
            for one_environment in environments:
                pre_main_callback = getattr(one_environment, 'pre_main_callback', None)
                if callable(pre_main_callback):
                    self.print('pre_main_callback detected on environment passed in and is invoked')
                    pre_main_callback()

        self.wait_for_everyone()

        # take care of model and parameters

        if isinstance(model, list):
            model = ModuleList(model)

        self.model = model
        self.noisable_model = Noisable(model, low_rank = noise_low_rank, noise_dtype = noise_dtype)

        # maybe sync model params and buffers

        if sync_on_init:
            self.sync_model_params_and_buffers_()

        # get param dictionary

        named_parameters_dict = dict(model.named_parameters())

        param_to_name_index = {param: name for name, param in named_parameters_dict.items()}
        self._param_to_name_index = param_to_name_index

        param_names = set(named_parameters_dict.keys())

        # default to all parameters to optimize with evo strategy

        self.scopes = None
        self.scope_names = None

        if isinstance(params_to_optimize, dict):
            self.scopes = dict()
            all_scoped_params = set()

            for scope_name, scope_params in params_to_optimize.items():
                resolved_scope_params = self._resolve_params_to_names(scope_params)
                assert all(name in param_names for name in resolved_scope_params), f'some parameters in scope {scope_name} are not found in the model'
                self.scopes[scope_name] = resolved_scope_params
                all_scoped_params |= resolved_scope_params

            self.scope_names = list(self.scopes)
            params_to_optimize = list(all_scoped_params)

        # a dict of environments gives one reward function per scope, so the keys must line up with the scopes

        if exists(self.environments):
            assert exists(self.scopes), 'when environment is a dict, params_to_optimize must also be a dict with the same scope names'
            assert set(self.environments) == set(self.scopes), f'environment keys {list(self.environments)} must match scope names {list(self.scopes)}'

        params_to_optimize = default(params_to_optimize, param_names)

        # convert to names using the helper method

        params_to_optimize = list(self._resolve_params_to_names(params_to_optimize))

        # validate

        assert all(name in param_names for name in params_to_optimize)
        assert len(params_to_optimize) > 0, 'nothing to optimize'

        self.param_names_to_optimize = sorted(params_to_optimize)

        # shapes

        self.param_shapes = {name: param.shape for name, param in named_parameters_dict.items()}

        # dtypes

        self.param_dtypes = {name: param.dtype for name, param in named_parameters_dict.items()}

        # hyperparameters

        self.noise_population_size = noise_population_size
        self.num_params = len(self.param_names_to_optimize)

        self.num_generations = num_generations

        # the function that transforms a tensor of fitness floats to the weight for the weighted average of the noise for rolling out 1x1 ES

        self.transform_fitness = transform_fitness # a function that gets called before converting to weights for the weighted noise update - eventually get rank normalization

        if isinstance(fitness_to_weighted_factor, str):
            if fitness_to_weighted_factor not in FITNESS_WEIGHT_FACTORS:
                raise ValueError(f'fitness_to_weighted_factor must be one of {list(FITNESS_WEIGHT_FACTORS.keys())}')
            fitness_to_weighted_factor = FITNESS_WEIGHT_FACTORS[fitness_to_weighted_factor]

        self.fitness_to_weighted_factor = fitness_to_weighted_factor

        self.mirror_sampling = mirror_sampling # mirror / antithetical sampling - reducing variance by doing positive + negative of noise and subtracting

        self.learning_rate = learning_rate

        # noise scale, which can be fixed or learned

        self.noise_scale = noise_scale

        self.learned_noise_scale = learned_noise_scale

        if learned_noise_scale:
            self.sigmas = ParameterList([Parameter(torch.ones_like(param) * noise_scale) for _, param in named_parameters_dict.items()])
            self.param_name_to_sigma_index = {name: i for i, name in enumerate(named_parameters_dict.keys())}

            min_noise_scale, max_noise_scale = noise_scale_clamp_range
            assert min_noise_scale > 0. and min_noise_scale < max_noise_scale

            self.sigma_clamp_ = lambda t: t.clamp_(*noise_scale_clamp_range)

        self.noise_scale_learning_rate = noise_scale_learning_rate

        # rolling out with a fixed seed

        self.rollout_fixed_seed = rollout_fixed_seed

        # anchored weight decay (AWD, Schweighofer et al. 2026)

        assert anchored_weight_decay_rate >= 0.

        self.anchored_weight_decay_rate = anchored_weight_decay_rate

        self.anchor_params = None

        if anchored_weight_decay_rate > 0.:
            self.anchor_params = {
                name: named_parameters_dict[name].detach().clone()
                for name in self.param_names_to_optimize
            }

        # maybe use optimizer to update, allow for Adam

        self.use_optimizer = use_optimizer
        self.optimizer = None

        if not exists(optimizer_klass):
            # AWD replaces weight decay toward zero, which erodes the checkpoint

            weight_decay = 0. if anchored_weight_decay_rate > 0. else 1e-2
            optimizer_klass = partial(SGD, nesterov = True, momentum = 0.1, weight_decay = weight_decay)

        if use_optimizer:
            optim_params = [named_parameters_dict[name] for name in self.param_names_to_optimize]
            self.optimizer = optimizer_klass(optim_params, lr = learning_rate, **optimizer_kwargs)

        self.use_sigma_optimizer = use_sigma_optimizer

        if learned_noise_scale and use_sigma_optimizer:
            self.sigma_optimizer = sigma_optimizer_klass(self.sigmas, lr = noise_scale_learning_rate, **sigma_optimizer_kwargs)

        # rejecting the fitnesses for a certain generation if this function is true

        self.use_scheduler = use_scheduler

        if use_scheduler and exists(scheduler_klass) and use_optimizer:
            self.scheduler = scheduler_klass(self.optimizer, **scheduler_kwargs)

        self.use_sigma_scheduler = use_sigma_scheduler

        if use_sigma_scheduler and exists(sigma_scheduler_klass) and use_sigma_optimizer:
            self.sigma_scheduler = sigma_scheduler_klass(self.sigma_optimizer, **sigma_scheduler_kwargs)

        self.reject_generation_fitnesses_if = reject_generation_fitnesses_if

        # checkpointing

        self.checkpoint_every = checkpoint_every

        self.checkpoint_folder = Path(checkpoint_path)
        self.checkpoint_folder.mkdir(parents = True, exist_ok = True)

    def _get_noise_scale(self, param_name):
        if not self.learned_noise_scale:
            return self.noise_scale

        sigma_index = self.param_name_to_sigma_index[param_name]
        return self.sigmas[sigma_index]

    @torch.no_grad()
    def anchored_weight_decay_(self, param_names):
        if not exists(self.anchor_params) or self.anchored_weight_decay_rate <= 0.:
            return

        named_params = dict(self.model.named_parameters())
        lr = self.optimizer.param_groups[0]['lr'] if exists(self.optimizer) else self.learning_rate
        decay_rate = lr * self.anchored_weight_decay_rate

        for name in param_names:
            param = named_params[name]
            anchor = self.anchor_params.get(name)

            if not exists(anchor):
                self.anchor_params[name] = param.detach().clone()
                continue

            if anchor.device != param.device:
                anchor = anchor.to(param.device)
                self.anchor_params[name] = anchor

            param.lerp_(anchor, decay_rate)

    @torch.no_grad()
    def set_init_anchor_(self, model_or_state = None):
        # anchor to a module, state dict, or the current weights

        named_params = dict(self.model.named_parameters())

        if not exists(model_or_state):
            state = named_params
        elif isinstance(model_or_state, Module):
            state = model_or_state.state_dict()
        else:
            state = model_or_state

        names = self.param_names_to_optimize if not exists(self.anchor_params) else self.anchor_params

        self.anchor_params = {
            name: state[name].detach().clone().to(named_params[name].device)
            for name in names
        }

    def reanchor_(self):
        # adopt current weights as anchor after interleaving with policy gradient training

        self.set_init_anchor_()

    @torch.inference_mode()
    def evolve_(
        self,
        fitnesses: list[float] | Tensor,
        seeds_for_population: list[int] | Tensor,
        scoped_names: set[str] | None = None
    ):
        use_optimizer = self.use_optimizer
        model = self.noisable_model

        if isinstance(fitnesses, list):
            fitnesses = tensor(fitnesses, dtype = torch.float32)

        if isinstance(seeds_for_population, list):
            seeds_for_population = tensor(seeds_for_population)

        fitnesses = fitnesses.to(self.device)
        seeds_for_population = seeds_for_population.to(self.device)

        # maybe transform fitnesses

        if exists(self.transform_fitness):
            fitnesses = self.transform_fitness(fitnesses)

        # maybe normalize the fitness with z-score

        fitnesses = self.fitness_to_weighted_factor(fitnesses)

        if self.mirror_sampling:
            fitness_pos, fitness_neg = fitnesses.unbind(dim = -1)
            weights = fitness_pos - fitness_neg
        else:
            weights = fitnesses

        weights /= self.noise_population_size * (2. if self.mirror_sampling else 1.)

        # anchored weight decay, before the optimizer / weight update

        active_names = self.param_names_to_optimize

        if exists(scoped_names):
            active_names = [name for name in active_names if name in scoped_names]

        self.anchored_weight_decay_(active_names)

        # update one seed at a time for enabling evolutionary strategy for large models

        for individual_seed, weight in zip(seeds_for_population.tolist(), weights.tolist()):

            individual_param_seeds = with_seed(individual_seed)(torch.randint)(0, MAX_SEED_VALUE, (self.num_params,))

            # setup noise config

            noise_config = dict(zip(self.param_names_to_optimize, individual_param_seeds.tolist()))

            if exists(scoped_names):
                noise_config = {k: v for k, v in noise_config.items() if k in scoped_names}

            noise_config_with_weight = dict()

            # loop through each noise

            for param_name, seed in noise_config.items():

                shape = self.param_shapes[param_name]
                dtype = self.param_dtypes[param_name]

                # reproduce the noise from the seed

                noise = with_seed(seed)(model.create_noise_)(shape, dtype = dtype)
                noise = noise.to(self.device)

                # scale the weight

                noise_scale = self._get_noise_scale(param_name)

                scaled_weight = weight / noise_scale

                if not use_optimizer:
                    scaled_weight = scaled_weight * self.learning_rate

                # set the noise weight

                noise_config_with_weight[param_name] = (noise, scaled_weight)

                # maybe learned sigma

                if self.learned_noise_scale:
                    one_grad_sigma = weight * (noise.float() ** 2 - 1) / noise_scale

                    sigma_index = self.param_name_to_sigma_index[param_name]
                    sigma = self.sigmas[sigma_index]

                    if self.use_sigma_optimizer:
                        accum_grad_(sigma, -one_grad_sigma)
                    else:
                        sigma.add_(one_grad_sigma * self.noise_scale_learning_rate)

            # now update params for one seed

            model.add_noise_(noise_config_with_weight, negate = use_optimizer, add_to_grad = use_optimizer)

        if use_optimizer:
            self.optimizer.step()
            self.optimizer.zero_grad()

            if self.use_scheduler and exists(self.scheduler):
                self.scheduler.step()

        if self.learned_noise_scale:
            if self.use_sigma_optimizer:
                self.sigma_optimizer.step()
                self.sigma_optimizer.zero_grad()

                if self.use_sigma_scheduler and exists(self.sigma_scheduler):
                    self.sigma_scheduler.step()

            for sigma in self.sigmas:
                self.sigma_clamp_(sigma)

    @torch.inference_mode()
    def forward(
        self,
        filename = 'evolved.model',
        num_generations = None,
        disable_distributed = False,
        rollback_model_at_end = False,
        verbose = None,
        scope: str | None = None,
        params_to_optimize: ParametersToOptimize | None = None
    ):
        verbose = default(verbose, self.verbose)

        # a scope restricts the population and the update to that scope's parameters and reward, for interleaving scopes phase by phase
        # otherwise a joint population is rolled out, each scope updated with its own reward when one is returned per scope

        dynamic_params = exists(params_to_optimize)

        scoped_names = None

        if exists(scope):
            assert exists(self.scopes) and scope in self.scopes, f'scope "{scope}" not found in passed parameter dictionary'
            scoped_names = self.scopes[scope]

        if exists(params_to_optimize):
            scoped_names = self._resolve_params_to_names(params_to_optimize)

        model = self.noisable_model.to(self.device)

        # maybe save model for rolling back (for meta-evo)

        original_state = self.snapshot_model_() if rollback_model_at_end else None

        # maybe sigmas

        if self.learned_noise_scale:
            self.sigmas = self.sigmas.to(self.device)

        # get world size, rank, and determine if distributed

        if disable_distributed:
            rank, world_size = 0, 1
        else:
            rank = self.accelerate.process_index
            world_size = self.accelerate.num_processes

        is_distributed = world_size > 1

        # prepare the fitnesses tensor, rounded up to the next multiple of the world size for convenience

        pop_size = self.noise_population_size
        num_pop_per_machine = ceil(pop_size / world_size)
        pop_size_round_up = num_pop_per_machine * world_size

        noise_indices = arange(pop_size_round_up).chunk(world_size)[rank]

        # maybe synced seed

        def maybe_get_synced_seed():
            seed = randint(0, int(1e9), (), device = self.device)

            if is_distributed:
                seed = self.accelerate.reduce(seed, reduction = 'sum')

            return seed.item()

        # through many generations

        num_generations = default(num_generations, self.num_generations)

        generation = 1

        fitnesses_across_generations = []

        # loop through generations

        while generation <= num_generations:

            # predetermine the seeds for each population
            # each seed is then used as a seed for all the parameters

            seeds_for_population = with_seed(maybe_get_synced_seed())(randint)(0, MAX_SEED_VALUE, (pop_size_round_up,))

            # divy up work across machine

            seeds_for_machine = seeds_for_population.chunk(world_size)[rank]

            fitnesses = []
            rewards_by_scope = False

            # seeds

            maybe_rollout_seed = maybe_get_synced_seed() if self.rollout_fixed_seed else None

            # now loop through the entire population of noise

            is_main = self.accelerate.is_main_process

            pbar = tqdm(zip(noise_indices, seeds_for_machine), total = len(seeds_for_machine), desc = f'Generation {generation}', disable = not (self.verbose and is_main))

            for noise_index, individual_seed in pbar:

                if noise_index >= pop_size:
                    fitnesses.append(None)
                    continue

                def get_fitness(negate = False, individual_seed = individual_seed, maybe_rollout_seed = maybe_rollout_seed):
                    nonlocal rewards_by_scope

                    individual_param_seeds = with_seed(individual_seed.item())(randint)(0, MAX_SEED_VALUE, (self.num_params,))
                    noise_config = dict(zip(self.param_names_to_optimize, individual_param_seeds.tolist()))

                    if exists(scoped_names):
                        noise_config = {k: v for k, v in noise_config.items() if k in scoped_names}

                    noise_config_with_scale = {name: (seed, self._get_noise_scale(name)) for name, seed in noise_config.items()}

                    with model.temp_add_noise_(noise_config_with_scale, negate = negate):

                        # a dict of environments gives one reward function per scope
                        # otherwise the single environment is called once, returning a scalar, or one reward per scope

                        rollout = with_seed(maybe_rollout_seed)

                        if exists(self.environments) and not exists(scope):
                            fitness = [rollout(self.environments[name])(model) for name in self.scope_names]
                        else:
                            env = self.environments[scope] if exists(scope) and exists(self.environments) else self.environment
                            fitness = rollout(env)(model)

                        fitness = resolve_rewards(fitness, scope, self.scope_names)

                    if isinstance(fitness, list):
                        assert not dynamic_params, 'per-scope rewards were returned, so pass `scope = ...` instead of `params_to_optimize = ...`'
                        rewards_by_scope = True

                    return fitness

                # evaluate

                fitness = get_fitness(negate = False)

                if not self.mirror_sampling:
                    fitnesses.append(fitness)

                    if exists(self.on_result):
                        self.on_result(fitness, pbar)

                    continue

                # handle mirror sampling

                fitness_mirrored = get_fitness(negate = True)

                fitnesses.append([fitness, fitness_mirrored])

                if isinstance(fitness, list):
                    avg_fitness = [(pos + neg) / 2 for pos, neg in zip(fitness, fitness_mirrored)]
                else:
                    avg_fitness = (fitness + fitness_mirrored) / 2

                if exists(self.on_result):
                    self.on_result(avg_fitness, pbar)

            pbar.close()

            # whether rewards are per scope is discovered from the rollouts, and needs to be agreed on across machines

            if is_distributed:
                flag = tensor(float(rewards_by_scope), device = self.device)
                rewards_by_scope = self.accelerate.reduce(flag, reduction = 'sum').item() > 0

            # pad the population to a multiple of the world size

            zero = [0.] * len(self.scope_names) if rewards_by_scope else 0.
            padding = [zero, zero] if self.mirror_sampling else zero

            fitnesses = [default(entry, padding) for entry in fitnesses]

            # normalize the fitness and weighted sum of all the noise is the update

            fitnesses = tensor(fitnesses, device = self.device, dtype = torch.float32)

            # all gather

            if is_distributed:
                fitnesses = self.accelerate.gather(fitnesses)

            # remove padding

            fitnesses = fitnesses[:pop_size]
            seeds_for_population = seeds_for_population[:pop_size]

            # validate fitnesses

            if exists(self.reject_generation_fitnesses_if) and self.reject_generation_fitnesses_if(fitnesses):
                self.print(f'[{generation}] fitnesses rejected')
                generation += 1
                continue

            # one joint population - with per-scope rewards, each scope is updated with its own column

            if rewards_by_scope:
                for name, scope_fitnesses in zip(self.scope_names, fitnesses.unbind(dim = -1)):
                    self.evolve_(scope_fitnesses, seeds_for_population, scoped_names = self.scopes[name])
            else:
                self.evolve_(fitnesses, seeds_for_population, scoped_names = scoped_names)

            # store

            fitnesses_across_generations.append(fitnesses)

            # on generation callback

            if exists(self.on_generation) and self.accelerate.is_main_process:
                self.on_generation(generation, fitnesses, self.model)

            # log

            if rewards_by_scope:
                fitness_msg = ' | '.join(
                    f'{name}: {scope_fitnesses.mean():.3f}'
                    for name, scope_fitnesses in zip(self.scope_names, fitnesses.unbind(dim = -1))
                )
            else:
                fitness_msg = f'{fitnesses.mean():.3f} | fitness std: {fitnesses.std():.3f}'

            msg = f'[{generation}] average fitness: {fitness_msg}'

            if self.learned_noise_scale:
                packed_sigma, _ = pack(list(self.sigmas), '*')
                avg_sigma = packed_sigma.mean().item()
                msg += f' | average sigma: {avg_sigma:.3f}'

            self.print(msg)

            # maybe checkpoint

            if (
                exists(self.checkpoint_every) and
                divisible_by(generation, self.checkpoint_every)
            ):
                self.checkpoint(f'{filename}.{generation}')

            # increment generation

            generation += 1

        self.print('evolution complete')

        # final checkpoint

        self.checkpoint(f'{filename}.final.{generation}')

        # maybe rollback

        if exists(original_state):
            self.restore_model_(original_state)

        # return fitnesses across generations
        # for meta-evolutionary (nesting EvoStrategy within the environment of another and optimizing some meta-network)

        if len(fitnesses_across_generations) == 0:
            return tensor([], device = self.device)

        return stack(fitnesses_across_generations)
