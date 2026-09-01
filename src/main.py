# -*- coding: utf-8 -*-
"""
This file is organized as four modules:
1. Settings: imports, paths, model/run parameters.
2. Analysis: recompute or strictly load cached analysis data.
3. Plot functions: one callable wrapper per plotting output from main.py.
4. Plot cells: # In[] cells that call the plot functions.
"""

# In[0] settings: imports, paths, and batch parameters
import json
import os
import pickle
import re
import sys
import time
import warnings
from dataclasses import dataclass, field
from typing import Optional
from scipy import stats

from analyses import *
import figures as figure_impl


CodePath = os.path.dirname(os.path.abspath(__file__))
os.chdir(CodePath)
RootPath = os.path.dirname(CodePath)
DataPath = os.path.join(RootPath, 'data')


DEFAULT_SUBJECT = 'detron'    
DEFAULT_DEVICE = 'cuda'
DEFAULT_MODE = 'auto'  # 'cache', 'recompute', or 'auto'

BATCH_PARAMS = {
    'attn_batch_size': 128,
    'weightmap_batch_size': 512,
    'eye_metric_workers': 4,
    'manip_batch_size': 128,
}

RUN_PLOT_CELLS = True

MODEL_FILES = {
    'omega': (
        '140sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl',
        '140sess_2layers_focalloss_48d2h_linearLN_0768b_fn.pkl',
    ),
    'detron': (
        '134sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl',
        '134sess_2layers_focalloss_48d2h_linearLN_0768b_fn.pkl',
    ),
}

def _safe_name(text):
    return re.sub(r'[^A-Za-z0-9_.-]+', '_', str(text)).strip('_')


def _model_tag(model_file):
    return _safe_name(os.path.splitext(os.path.basename(model_file))[0])


def reconstruction_correlation_cache_name(stage_name, solver_name):
    suffix = '' if solver_name == 'bilinear' else f'_{solver_name}'
    return f'{stage_name}{suffix}_samplewise'


@dataclass
class AnalysisConfig:
    subject: str = DEFAULT_SUBJECT
    device: str = DEFAULT_DEVICE
    model_files: tuple = field(default_factory=lambda: MODEL_FILES[DEFAULT_SUBJECT])
    data_path: str = DataPath
    root_path: str = RootPath
    batch: dict = field(default_factory=lambda: dict(BATCH_PARAMS))
    model_path: Optional[str] = None
    eyedata_path: Optional[str] = None
    gamedata_path: Optional[str] = None
    jsdata_path: Optional[str] = None
    intermediate_data_path: Optional[str] = None
    result_path: Optional[str] = None

    def __post_init__(self):
        if self.subject not in MODEL_FILES and self.model_files is None:
            raise ValueError(f'Unsupported subject: {self.subject}')
        if self.model_files is None:
            self.model_files = MODEL_FILES[self.subject]
        m1 = self.model_files[0]
        tag = _model_tag(m1)
        if self.model_path is None:
            self.model_path = os.path.join(self.data_path, f'{self.subject}_models')
        if self.eyedata_path is None:
            self.eyedata_path = os.path.join(self.data_path, f'{self.subject}_eyedata')
        if self.gamedata_path is None:
            self.gamedata_path = os.path.join(self.data_path, f'{self.subject}_gamedata')
        if self.jsdata_path is None:
            self.jsdata_path = os.path.join(self.data_path, f'{self.subject}_joystickdata')
        if self.intermediate_data_path is None:
            self.intermediate_data_path = os.path.join(self.data_path, 'intermediate_data')
        if self.result_path is None:
            self.result_path = os.path.join(self.root_path, 'results')
        self.model_tag = tag

    def cache_path(self, name):
        if name.startswith((
            'condensed_model_recon',
            'condensed_model_crosscorr',
            'l2_reconpearsoncorr_tiles',
            'dist_recon_models',
            'chunk_recon_models',
        )):
            name = f'{name}_skip_unassigned_direction'
        if name.startswith(('condensed_model_recon', 'condensed_model_crosscorr')):
            name = f'{name}_l1spatialavg_keepframe'
        if name.startswith('condensed_model_crosscorr'):
            name = f'{name}_matched_original_cat0'
        filename = f'{name}_{self.subject}_{self.model_tag}.pkl'
        return os.path.join(self.intermediate_data_path, filename)

    def solver_cache_path(self, solver_name):
        return self.cache_path(f'latentmaps_{solver_name}')


CONFIG = AnalysisConfig(subject=DEFAULT_SUBJECT, device=DEFAULT_DEVICE)


def make_config(subject=DEFAULT_SUBJECT, device=DEFAULT_DEVICE,
                model_files=None, intermediate_data_path=None, result_path=None):
    return AnalysisConfig(
        subject=subject,
        device=device,
        model_files=model_files if model_files is not None else MODEL_FILES[subject],
        intermediate_data_path=intermediate_data_path,
        result_path=result_path,
    )


# In[1] analysis module: shared cache helpers
VALID_CACHE_MODES = {'cache', 'recompute', 'auto'}


def ensure_dirs(config):
    os.makedirs(config.intermediate_data_path, exist_ok=True)
    os.makedirs(config.result_path, exist_ok=True)


def validate_mode(mode):
    if mode not in VALID_CACHE_MODES:
        raise ValueError(f'Unsupported mode {mode!r}; expected one of {sorted(VALID_CACHE_MODES)}')
    return mode


def prerequisite_mode(mode):
    """Use auto for prerequisites only when the requesting stage uses auto."""
    return 'auto' if validate_mode(mode) == 'auto' else 'cache'


def load_pickle_strict(path, recompute_hint=None):
    if not os.path.exists(path):
        msg = f'Missing cached analysis data: {path}'
        if recompute_hint:
            msg += f'\nRun the matching analysis with mode="recompute": {recompute_hint}'
        raise FileNotFoundError(msg)
    print(f'loading {path}')
    with open(path, 'rb') as f:
        return pickle.load(f)


def dump_pickle(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(payload, f)
    print(f'saved {path}')
    return payload


def dump_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2)
    print(f'saved {path}')
    return payload


def cache_or_recompute(path, mode, compute_fn, recompute_hint=None):
    mode = validate_mode(mode)
    if mode == 'cache':
        return load_pickle_strict(path, recompute_hint=recompute_hint)
    if mode == 'auto' and os.path.exists(path):
        return load_pickle_strict(path, recompute_hint=recompute_hint)
    if mode == 'auto':
        print(f'cache missing; recomputing because mode="auto": {path}')
    else:
        print(f'recomputing: {path}')
    payload = compute_fn()
    return dump_pickle(path, payload)


def load_models(subject, model_path, device, model_files):
    if len(model_files) != 2:
        raise ValueError(f'model_files must contain exactly 2 entries, got: {model_files!r}')
    m1, m2 = model_files
    load_file = os.path.join(model_path, m1)
    if not os.path.exists(load_file):
        raise FileNotFoundError(load_file)
    with open(load_file, 'rb') as file:
        log, state_dict, configs = pickle.load(file)
    configs['device'] = device
    model = visual2action_3(configs).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    model_ln = None
    configs_ln = None
    log_ln = None
    if m2 is not None:
        load_file = os.path.join(model_path, m2)
        if not os.path.exists(load_file):
            raise FileNotFoundError(load_file)
        with open(load_file, 'rb') as file:
            log_ln, state_dict, configs_ln = pickle.load(file)
        configs_ln['device'] = device
        model_ln = visual2action_3_linearLN(configs_ln).to(device)
        model_ln.load_state_dict(state_dict, strict=False)
        model_ln.eval()

    return m1, m2, model, model_ln, configs, configs_ln, log, log_ln


def load_split(subject, model_path, gamedata_path):
    fns_board = os.listdir(gamedata_path)
    data_split_csv = os.path.join(model_path, f'data_split_{subject}.csv')
    train_files, validate_files, test_files = load_split_for_files(
        fns_board, data_split_csv, subject=subject, strict=True
    )
    train_sess = filenames_to_session_indices(fns_board, train_files)
    validate_sess = filenames_to_session_indices(fns_board, validate_files)
    test_sess = filenames_to_session_indices(fns_board, test_files)
    print(f'loaded data split from {data_split_csv}')
    print(f'n train/validate/test sessions: {len(train_sess)}/{len(validate_sess)}/{len(test_sess)}')
    return fns_board, train_sess, validate_sess, test_sess


def initialize_geometry(gamedata_path, device):
    game_info, action, inds, observation, _, _, s_gpu, action_gpu = prepare_data(
        0, gamedata_path, '', device=device
    )
    junc_labels, junctions = assign_junction_labels(s_gpu)
    juncs = np.flipud(np.array(junctions)).T
    pac_tile = generate_walkable_map(s_gpu)[2:34].astype(int)
    walkable = pac_tile.copy()
    walkable[13:17, 13:15] = 1
    return s_gpu, action_gpu, juncs, pac_tile, walkable


def first_matching_board_index(eye_filename, fns_board):
    matches = np.where([eye_filename[:18] in board_file for board_file in fns_board])[0]
    if len(matches) == 0:
        return None
    return matches[0]












@dataclass
class Runtime:
    config: AnalysisConfig
    fns_eye: list
    fns_js: list
    fns_board: list
    train_sess: np.ndarray
    validate_sess: np.ndarray
    test_sess: np.ndarray
    lookup: dict
    model: object
    model_ln: object
    configs: dict
    configs_ln: dict
    log: object
    log_ln: object
    s0: object
    a0: object
    juncs: np.ndarray
    pac_tile: np.ndarray
    walkable: np.ndarray


def prepare_runtime(config=CONFIG):
    if config.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but torch.cuda.is_available() is False')
    ensure_dirs(config)
    fns_eye = os.listdir(config.eyedata_path)
    fns_js = os.listdir(config.jsdata_path)
    fns_board, train_sess, validate_sess, test_sess = load_split(
        config.subject, config.model_path, config.gamedata_path
    )
    lookup = build_session_lookup(fns_board, fns_eye, fns_js)
    m1, m2, model, model_ln, configs, configs_ln, log, log_ln = load_models(
        config.subject, config.model_path, config.device, config.model_files
    )
    s0, a0, juncs, pac_tile, walkable = initialize_geometry(
        config.gamedata_path, config.device
    )
    return Runtime(
        config=config,
        fns_eye=fns_eye,
        fns_js=fns_js,
        fns_board=fns_board,
        train_sess=train_sess,
        validate_sess=validate_sess,
        test_sess=test_sess,
        lookup=lookup,
        model=model,
        model_ln=model_ln,
        configs=configs,
        configs_ln=configs_ln,
        log=log,
        log_ln=log_ln,
        s0=s0,
        a0=a0,
        juncs=juncs,
        pac_tile=pac_tile,
        walkable=walkable,
    )


RUNTIME = None


def get_runtime(config=CONFIG, refresh=False):
    global RUNTIME
    if refresh or RUNTIME is None or RUNTIME.config is not config:
        RUNTIME = prepare_runtime(config)
    return RUNTIME


# In[2] analysis module: shared/latent map solvers
























# In[3] analysis module: stage runners
def analyze_correlations(config=CONFIG, mode=DEFAULT_MODE):
    rt = get_runtime(config)
    path = config.cache_path('results')

    def compute():
        return run_correlation_stage(
            config.subject, rt.model, rt.configs, rt.fns_board, rt.fns_eye, rt.fns_js,
            rt.lookup, config.eyedata_path, config.gamedata_path, config.jsdata_path,
            config.intermediate_data_path, config.batch['attn_batch_size'],
            config.batch['eye_metric_workers'], config.batch['manip_batch_size'],
            config.device
        )

    return cache_or_recompute(path, mode, compute, 'analyze_correlations(CONFIG, mode="recompute")')


def analyze_weightmaps(config=CONFIG, mode=DEFAULT_MODE):
    rt = get_runtime(config)
    path = config.cache_path('maze_obj_weightmap')
    objattn_paths = [
        config.cache_path(f'objattn_{dataset}')
        for dataset in ('train', 'test')
    ]

    def compute():
        AttnWeightMap, AttnMazeComp, attnWM, attnWM_nospatial, attnWM_nospatial_mean, objattn_payloads = run_weightmap_stage(
            config.subject, rt.model, rt.configs, config.gamedata_path, config.intermediate_data_path,
            rt.juncs, rt.pac_tile, rt.walkable, config.batch['weightmap_batch_size'],
            config.batch['attn_batch_size'], config.device
        )
        for dataset in ('train', 'test'):
            named_path = config.cache_path(f'objattn_{dataset}')
            dump_pickle(named_path, objattn_payloads[dataset])
        return [AttnWeightMap, AttnMazeComp]

    if mode == 'auto' and os.path.exists(path) and any(
        not os.path.exists(named_path) for named_path in objattn_paths
    ):
        print('weightmap cache sidecars missing; recomputing weightmaps and objattn caches')
        payload = dump_pickle(path, compute())
    else:
        payload = cache_or_recompute(path, mode, compute, 'analyze_weightmaps(CONFIG, mode="recompute")')
    AttnWeightMap, AttnMazeComp = payload
    patchID, p, attnWM, attnWM_nospatial, attnWM_nospatial_mean = derive_weightmap_features(
        AttnWeightMap, AttnMazeComp, rt.walkable, rt.configs
    )
    return {
        'AttnWeightMap': AttnWeightMap,
        'AttnMazeComp': AttnMazeComp,
        'patchID': patchID,
        'p': p,
        'attnWM': attnWM,
        'attnWM_nospatial': attnWM_nospatial,
        'attnWM_nospatial_mean': attnWM_nospatial_mean,
    }


def analyze_multilinear(config=CONFIG, mode=DEFAULT_MODE):
    path = config.cache_path('multilinearmodel_of_PatchAttn')

    def compute():
        if prerequisite_mode(mode) == 'auto':
            analyze_weightmaps(config, mode='auto')
        train_payload = load_pickle_strict(
            config.cache_path('objattn_train'),
            recompute_hint='analyze_weightmaps(CONFIG, mode="recompute")',
        )
        test_payload = load_pickle_strict(
            config.cache_path('objattn_test'),
            recompute_hint='analyze_weightmaps(CONFIG, mode="recompute")',
        )
        return run_multilinear_stage(train_payload, test_payload)

    return cache_or_recompute(path, mode, compute, 'analyze_multilinear(CONFIG, mode="recompute")')


def analyze_latentmaps(config=CONFIG, solver_name='feature_specific_weight', mode=DEFAULT_MODE):
    weightmaps = analyze_weightmaps(config, mode=prerequisite_mode(mode))
    path = config.solver_cache_path(solver_name)

    def compute():
        return run_shared_map_solver(weightmaps['attnWM_nospatial_mean'], solver_name)

    return cache_or_recompute(path, mode, compute, f'analyze_latentmaps(CONFIG, {solver_name!r}, mode="recompute")')


def analyze_mean_bottomup(config=CONFIG, mode=DEFAULT_MODE):
    rt = get_runtime(config)
    path = config.cache_path('mean_bottomupattn')
    return cache_or_recompute(
        path,
        mode,
        lambda: compute_mean_bottomup_attention(
            rt.model, config.gamedata_path, device=config.device, n_sessions=135,
            batch_size=config.batch['attn_batch_size'], by_head=True, value_sample_limit=None,
        ),
        'analyze_mean_bottomup(CONFIG, mode="recompute")',
    )


def analyze_linearized_l1(config=CONFIG, mode=DEFAULT_MODE):
    rt = get_runtime(config)
    path = config.cache_path('linearized_l1_corr')
    return cache_or_recompute(
        path,
        mode,
        lambda: compute_linearized_l1_corr(
            rt.model, rt.model_ln, rt.fns_eye, rt.fns_board, config.gamedata_path,
            device=config.device
        ),
        'analyze_linearized_l1(CONFIG, mode="recompute")',
    )


def analyze_human_model(config=CONFIG, mode=DEFAULT_MODE):
    rt = get_runtime(config)
    path = config.cache_path('human_model_twoframe_nonmaze_pacman_excluded_partner_matched_boxplot')
    if config.subject != 'omega':
        raise ValueError('human_model analysis is omega-only in the original main.py')
    return cache_or_recompute(
        path,
        mode,
        lambda: compute_human_model_cache_twoframe_nonmaze_pacman_excluded(
            config.subject, rt.model, rt.configs, rt.fns_board,
            os.listdir(os.path.join(config.data_path, 'eyedata_for_human_experiment')),
            os.path.join(config.data_path, 'eyedata_for_human_experiment'),
            os.path.join(config.data_path, 'human_data'),
            config.gamedata_path,
            device=config.device,
            rollout_batch_size=config.batch['attn_batch_size'],
        ),
        'analyze_human_model(CONFIG, mode="recompute")',
    )


def analyze_condensed_model(config=CONFIG, solver_name='feature_specific_weight', mode=DEFAULT_MODE):
    rt = get_runtime(config)
    dependency_mode = prerequisite_mode(mode)
    weightmaps = analyze_weightmaps(config, mode=dependency_mode)
    model_paras = analyze_multilinear(config, mode=dependency_mode)[0]
    latentmaps = analyze_latentmaps(config, solver_name, mode=dependency_mode)
    recon_sharemapWM = latentmaps[0]
    suffix = '' if solver_name == 'bilinear' else f'_{solver_name}'
    recon_path = config.cache_path(f'condensed_model_recon{suffix}')
    cross_path = config.cache_path(f'condensed_model_crosscorr{suffix}')

    def compute():
        d_rolloutrecon_smo, d_shuf_rolloutrecon_smo, crosscorr_payload, terms = compute_condensed_model_recon_and_crosscorr(
            config.subject, rt.model, rt.model_ln, rt.configs, rt.fns_eye, rt.fns_board,
            config.eyedata_path, config.gamedata_path, config.intermediate_data_path,
            recon_sharemapWM, weightmaps['AttnMazeComp'], model_paras, rt.walkable,
            device=config.device, return_shuffle_dist=True,
            return_matched_original_cat0=True,
            original_attn_batch_size=config.batch['attn_batch_size'],
        )
        if not isinstance(crosscorr_payload, dict) or crosscorr_payload.get('version') != 2:
            raise ValueError('Condensed cross-correlation computation did not return the required version-2 payload')
        recon_payload = {
            'distance_by_session': d_rolloutrecon_smo,
            'shuffle_distance_by_session': d_shuf_rolloutrecon_smo,
            'direction_assignment_policy': 'skip_unassigned_direction',
            'l1_kernel_mode': 'spatial_average_keep_time',
        }
        dump_pickle(recon_path, recon_payload)
        dump_pickle(cross_path, crosscorr_payload)
        return {'recon': recon_payload, 'crosscorr': crosscorr_payload, 'terms': terms}

    if mode == 'cache':
        recon = load_pickle_strict(recon_path, 'analyze_condensed_model(..., mode="recompute")')
        cross = load_pickle_strict(cross_path, 'analyze_condensed_model(..., mode="recompute")')
        if not isinstance(cross, dict) or cross.get('version') != 2:
            raise ValueError('Condensed cross-correlation cache is not version 2; rerun analyze_condensed_model(..., mode="recompute")')
        return {'recon': recon, 'crosscorr': cross, 'terms': None}
    if mode == 'auto' and os.path.exists(recon_path) and os.path.exists(cross_path):
        recon = load_pickle_strict(recon_path)
        cross = load_pickle_strict(cross_path)
        if not isinstance(cross, dict) or cross.get('version') != 2:
            raise ValueError('Condensed cross-correlation cache is not version 2; rerun analyze_condensed_model(..., mode="recompute")')
        return {'recon': recon, 'crosscorr': cross, 'terms': None}
    return compute()




def analyze_l2_reconpearsoncorr(config=CONFIG, solver_name='feature_specific_weight', mode=DEFAULT_MODE):
    rt = get_runtime(config)
    dependency_mode = prerequisite_mode(mode)
    weightmaps = analyze_weightmaps(config, mode=dependency_mode)
    model_paras = analyze_multilinear(config, mode=dependency_mode)[0]
    latentmaps = analyze_latentmaps(config, solver_name, mode=dependency_mode)
    recon_sharemapWM = latentmaps[0]
    suffix = '' if solver_name == 'bilinear' else f'_{solver_name}'
    path = config.cache_path(f'l2_reconpearsoncorr_tiles{suffix}')

    def compute():
        feat_ind = np.concatenate((range(1, 17), range(18, 34)))
        all_tok0 = np.arange(224)
        pearson_all_tiles = []
        pearson_nonempty_tiles = []
        skipped_unassigned_direction = 0
        was_training = rt.model.training
        rt.model.eval()
        try:
            with torch.inference_mode():
                for i_file, fn in tqdm(list(enumerate(rt.fns_eye)), desc='l2 recon pearson sessions', dynamic_ncols=True, file=sys.stdout):
                    i_boardfile = first_matching_board_index(fn, rt.fns_board)
                    if i_boardfile is None:
                        print(f'{i_file} skipped')
                        continue
                    _, _, _, _, _, _, s_, a_ = prepare_data(i_boardfile, '', config.gamedata_path, device=config.device)
                    reconl2 = recon_l2attn_multilinear(
                        recon_sharemapWM, weightmaps['AttnMazeComp'], model_paras, s_, a_, walkable=rt.walkable
                    )
                    gt_attn = get_allattn(rt.model, s_, a_, softmax=False)
                    for i in range(s_.shape[0]):
                        if not np.all(np.isfinite(reconl2[i])):
                            skipped_unassigned_direction += 1
                            continue
                        state = deformat(s_[i])
                        non_emp_t = np.fliplr(np.array(np.where(state[..., feat_ind].sum(-1) > 0)).T)
                        nonempty_tok0 = np.unique([coor2tokind(pos) for pos in non_emp_t]) - 1
                        pearson_all_tiles.append(np.array([
                            pearson_corr_safe(reconl2[i, 0, all_tok0], gt_attn[i, 2, all_tok0]),
                            pearson_corr_safe(reconl2[i, 1, all_tok0], gt_attn[i, 3, all_tok0]),
                        ]))
                        pearson_nonempty_tiles.append(np.array([
                            pearson_corr_safe(reconl2[i, 0, nonempty_tok0], gt_attn[i, 2, nonempty_tok0]),
                            pearson_corr_safe(reconl2[i, 1, nonempty_tok0], gt_attn[i, 3, nonempty_tok0]),
                        ]))
        finally:
            if was_training:
                rt.model.train()
        return {
            'pearson_all_tiles': np.array(pearson_all_tiles),
            'pearson_nonempty_tiles': np.array(pearson_nonempty_tiles),
            'shared_map_method': solver_name,
            'direction_assignment_policy': 'skip_unassigned_direction',
            'n_skipped_unassigned_direction': skipped_unassigned_direction,
        }

    return cache_or_recompute(path, mode, compute, f'analyze_l2_reconpearsoncorr(CONFIG, {solver_name!r}, mode="recompute")')








def analyze_dist_models(config=CONFIG, solver_name='feature_specific_weight', mode=DEFAULT_MODE):
    rt = get_runtime(config)
    dependency_mode = prerequisite_mode(mode)
    weightmaps = analyze_weightmaps(config, mode=dependency_mode)
    model_paras = analyze_multilinear(config, mode=dependency_mode)[0]
    latentmaps = analyze_latentmaps(config, solver_name, mode=dependency_mode)
    suffix = '' if solver_name == 'bilinear' else f'_{solver_name}'
    path = config.cache_path(reconstruction_correlation_cache_name('dist_recon_models', solver_name))

    def compute():
        _, _, _, _, _, _, s_ref, a_ref = prepare_data(0, config.gamedata_path, '', device=config.device)
        edist, ddist, mdist = getdist(s_ref, rt.walkable)
        corrs_dist = []
        corrs_dist_by_sample = []
        recon_attnWM_last = None
        example_recon = {}

        was_training = rt.model.training
        rt.model.eval()
        try:
            with torch.inference_mode():
                for dist_name, dist_heu in (('edist', edist), ('ddist', ddist), ('mdist', mdist)):
                    _, recon_attnWM, _, recon_AMC = reconstruct_distance_from_saved_latent(
                        dist_heu, latentmaps, rt.configs, weightmaps['AttnMazeComp'], rt.walkable
                    )
                    reconl2 = recon_l2attn_multilinear(
                        recon_attnWM, recon_AMC, model_paras, s_ref, a_ref, walkable=rt.walkable, weight_decrease='power'
                    )
                    rcst_corr = recon_accuracy(
                        recon_attnWM, recon_AMC, [], s_ref, a_ref, rt.model, rt.configs,
                        i_model=None, walkable=rt.walkable, monkey=config.subject, l2attn_recon=reconl2
                    )
                    corrs_dist.append(rcst_corr.mean(0))
                    corrs_dist_by_sample.append(rcst_corr)
                    recon_attnWM_last = recon_attnWM
                    example_recon[dist_name] = {10: recon_attnWM[10]}

                eshuf = edist[np.random.permutation(edist.shape[0])]
                dshuf = ddist[np.random.permutation(ddist.shape[0])]
                mshuf = mdist[np.random.permutation(mdist.shape[0])]
                corrs_dist_shuf = []
                corrs_dist_shuf_by_sample = []
                for dist_heu in (eshuf, dshuf, mshuf):
                    _, recon_attnWM, _, recon_AMC = reconstruct_distance_from_saved_latent(
                        dist_heu, latentmaps, rt.configs, weightmaps['AttnMazeComp'], rt.walkable
                    )
                    reconl2 = recon_l2attn_multilinear(
                        recon_attnWM, recon_AMC, model_paras, s_ref, a_ref, walkable=rt.walkable, weight_decrease='power'
                    )
                    rcst_corr = recon_accuracy(
                        recon_attnWM, recon_AMC, [], s_ref, a_ref, rt.model, rt.configs,
                        i_model=None, walkable=rt.walkable, monkey=config.subject, l2attn_recon=reconl2
                    )
                    corrs_dist_shuf.append(rcst_corr.mean(0))
                    corrs_dist_shuf_by_sample.append(rcst_corr)
        finally:
            if was_training:
                rt.model.train()

        latent_corr = []
        for j in tqdm(range(34)):
            tmp = [[], []]
            for head in range(2):
                for ith_dir in range(weightmaps['attnWM_nospatial_mean'][j].shape[0]):
                    latent_map, _, _ = saved_latent_components(latentmaps, j, ith_dir, head)
                    tmp[head].append(np.corrcoef(latent_map.squeeze(), recon_attnWM_last[j][ith_dir, head, ..., 0])[0, 1])
            latent_corr.append(np.array(tmp))

        payload = {
            'corrs_dist': np.array(corrs_dist),
            'corrs_dist_shuf': np.array(corrs_dist_shuf),
            'corrs_dist_by_sample': np.stack(corrs_dist_by_sample, axis=0),
            'corrs_dist_shuf_by_sample': np.stack(corrs_dist_shuf_by_sample, axis=0),
            'latent_corr': latent_corr,
            'edist': edist,
            'ddist': ddist,
            'mdist': mdist,
            'example_recon': example_recon,
            'shared_map_method': solver_name,
            'correlation_distribution_version': 1,
        }
        return payload

    return cache_or_recompute(path, mode, compute, f'analyze_dist_models(CONFIG, {solver_name!r}, mode="recompute")')


def analyze_chunk_models(config=CONFIG, solver_name='feature_specific_weight', mode=DEFAULT_MODE):
    rt = get_runtime(config)
    dependency_mode = prerequisite_mode(mode)
    weightmaps = analyze_weightmaps(config, mode=dependency_mode)
    model_paras = analyze_multilinear(config, mode=dependency_mode)[0]
    latentmaps = analyze_latentmaps(config, solver_name, mode=dependency_mode)
    suffix = '' if solver_name == 'bilinear' else f'_{solver_name}'
    path = config.cache_path(reconstruction_correlation_cache_name('chunk_recon_models', solver_name))

    def compute():
        _, _, _, _, _, _, s_ref, a_ref = prepare_data(0, config.gamedata_path, '', device=config.device)
        corrs_chunk = []
        corrs_rand = []
        corrs_chunk_by_sample = []
        corrs_rand_by_sample = []
        example_recon = {}
        for n in (8, 16, 32, 64):
            pcs = getchunks(subject=config.subject, method='fastica', n_cp=n, seqlength=100, walkable=rt.walkable, datapath=config.data_path)
            _, recon_attnWM, _, recon_AMC = reconstruct_chunk_from_saved_latent(
                pcs, latentmaps, rt.configs, weightmaps['AttnMazeComp'], rt.walkable
            )
            reconl2 = recon_l2attn_multilinear(
                recon_attnWM, recon_AMC, model_paras, s_ref, a_ref, walkable=rt.walkable, weight_decrease='power'
            )
            rcst_corr = recon_accuracy(
                recon_attnWM, recon_AMC, [], s_ref, a_ref, rt.model, rt.configs,
                i_model=None, walkable=rt.walkable, monkey=config.subject, l2attn_recon=reconl2
            )
            corrs_chunk.append(rcst_corr.mean(0))
            corrs_chunk_by_sample.append(rcst_corr)
            if n in (8, 32):
                example_recon[n] = recon_attnWM
        for n in (8, 16, 32, 64):
            pcs = getchunks(subject='agent', method='fastica', n_cp=n, seqlength=100, walkable=rt.walkable, datapath=config.data_path)
            _, recon_attnWM, _, recon_AMC = reconstruct_chunk_from_saved_latent(
                pcs, latentmaps, rt.configs, weightmaps['AttnMazeComp'], rt.walkable
            )
            reconl2 = recon_l2attn_multilinear(
                recon_attnWM, recon_AMC, model_paras, s_ref, a_ref, walkable=rt.walkable, weight_decrease='power'
            )
            rcst_corr = recon_accuracy(
                recon_attnWM, recon_AMC, [], s_ref, a_ref, rt.model, rt.configs,
                i_model=None, walkable=rt.walkable, monkey=config.subject, l2attn_recon=reconl2
            )
            corrs_rand.append(rcst_corr.mean(0))
            corrs_rand_by_sample.append(rcst_corr)
        return {
            'corrs_chunk': np.array(corrs_chunk),
            'corrs_rand': np.array(corrs_rand),
            'corrs_chunk_by_sample': np.stack(corrs_chunk_by_sample, axis=0),
            'corrs_rand_by_sample': np.stack(corrs_rand_by_sample, axis=0),
            'example_recon': example_recon,
            'shared_map_method': solver_name,
            'correlation_distribution_version': 1,
        }

    return cache_or_recompute(path, mode, compute, f'analyze_chunk_models(CONFIG, {solver_name!r}, mode="recompute")')


def analyze_alternative_models(config=CONFIG, mode=DEFAULT_MODE):
    path = config.cache_path('alternative_patchattnmodels_v2_corrected')

    def compute():
        if prerequisite_mode(mode) == 'auto':
            analyze_weightmaps(config, mode='auto')
        selind = np.concatenate((range(30), range(90, 91)))
        train_payload = load_pickle_strict(
            config.cache_path('objattn_train'),
            recompute_hint='analyze_weightmaps(CONFIG, mode="recompute")',
        )
        test_payload = load_pickle_strict(
            config.cache_path('objattn_test'),
            recompute_hint='analyze_weightmaps(CONFIG, mode="recompute")',
        )
        mPARs, RCCo, RCC = [], [], []
        for i_model in tqdm(range(1, 8), desc='alternative patch-attn models', dynamic_ncols=True, file=sys.stdout):
            m_params_, rcc_, rcco_ = multilinear_model_fitting_altermodels(
                selind, model=i_model, monkey=config.subject, datapath=config.intermediate_data_path,
                train_payload=train_payload, test_payload=test_payload, device=config.device,
            )
            RCCo.append(np.array(rcco_))
            RCC.append(np.array(rcc_))
            mPARs.append(m_params_)
        return [mPARs, np.array(RCC), np.array(RCCo)]

    return cache_or_recompute(
        path,
        mode,
        compute,
        'analyze_alternative_models(CONFIG, mode="recompute")',
    )


def analyze_reviewer_response(config=CONFIG, mode=DEFAULT_MODE):
    rt = get_runtime(config)
    path = config.cache_path('reviewer_response')
    return cache_or_recompute(
        path,
        mode,
        lambda: compute_reviewer_response_accuracy(
            rt.model, rt.test_sess, config.data_path, f'{config.subject}_gamedata',
            device=config.device, batch_size=128
        ),
        'analyze_reviewer_response(CONFIG, mode="recompute")',
    )


def analyze_cross_subject_distances(config=CONFIG, mode=DEFAULT_MODE):
    """Cache the two cross-subject distance analyses once from the Omega run."""
    if config.subject != 'omega':
        raise ValueError('Cross-subject distance analysis is omega-only to avoid duplicate computation')

    dependency_cache_mode = prerequisite_mode(mode)
    detron_config = _cross_individual_subject_config(config, 'detron')
    analyze_correlations(config, mode=dependency_cache_mode)
    analyze_correlations(detron_config, mode=dependency_cache_mode)

    outputs = {}
    for model_config, data_config in (
        (config, detron_config),
        (detron_config, config),
    ):
        model_subject = model_config.subject
        data_subject = data_config.subject
        label = f'{model_subject}_model_on_{data_subject}_data'
        path = model_config.cache_path(
            f'cross_subject_distance_{model_subject}_on_{data_subject}'
        )

        def compute_pair(model_config=model_config, data_config=data_config):
            model_runtime = get_runtime(model_config)
            data_runtime = get_runtime(data_config)
            return compute_cross_subject_distance_cache(
                model_config.subject,
                data_config.subject,
                model_runtime.model,
                data_runtime.fns_board,
                data_runtime.fns_eye,
                data_runtime.fns_js,
                data_config.eyedata_path,
                data_config.gamedata_path,
                attn_batch_size=data_config.batch['attn_batch_size'],
                eye_metric_workers=data_config.batch['eye_metric_workers'],
                device=data_config.device,
            )

        outputs[label] = cache_or_recompute(
            path,
            mode,
            compute_pair,
            f'analyze_cross_subject_distances(CONFIG, mode="recompute") for {label}',
        )
    return outputs


def _cross_individual_subject_config(config, subject):
    return AnalysisConfig(
        subject=subject,
        device=config.device,
        model_files=MODEL_FILES[subject],
        data_path=config.data_path,
        root_path=config.root_path,
        batch=dict(config.batch),
        intermediate_data_path=config.intermediate_data_path,
        result_path=config.result_path,
    )


def _load_cross_individual_nonempty_distances(model_config, data_subject):
    model_subject = model_config.subject
    if model_subject == data_subject:
        path = model_config.cache_path('results')
        payload = load_pickle_strict(path, recompute_hint='analyze_correlations(CONFIG, mode="recompute")')
        if not isinstance(payload, (list, tuple)) or len(payload) < 4:
            raise ValueError(
                f'Expected the standard results payload with at least four entries at {path}, '
                f'got {type(payload).__name__} of length {len(payload) if hasattr(payload, "__len__") else "unknown"}'
            )
        d_rollout_nonempty, d_shuf_nonempty = payload[2], payload[3]
    else:
        path = model_config.cache_path(f'cross_subject_distance_{model_subject}_on_{data_subject}')
        payload = load_pickle_strict(
            path,
            recompute_hint=(
                'recompute the cross-subject distance cache for '
                f'{model_subject}_model_on_{data_subject}_data'
            ),
        )
        if not isinstance(payload, dict):
            raise ValueError(f'Expected a dictionary cross-subject payload at {path}, got {type(payload).__name__}')
        required_keys = ('d_rollout_nonempty', 'd_shuf_nonempty')
        missing_keys = [key for key in required_keys if key not in payload]
        if missing_keys:
            raise ValueError(f'Cross-subject payload at {path} is missing required keys: {missing_keys}')
        d_rollout_nonempty = payload['d_rollout_nonempty']
        d_shuf_nonempty = payload['d_shuf_nonempty']
    return d_rollout_nonempty, d_shuf_nonempty, path










def compute_cross_individual_nonempty_rank_distance_stats(config=CONFIG, mode=DEFAULT_MODE):
    """Summarize session-wise nonempty-tile rank-distance correlations across individuals."""
    if config.subject != 'omega':
        raise ValueError('Cross-individual reviewer statistics are omega-only to avoid duplicate computation')
    analyze_cross_subject_distances(config, mode=prerequisite_mode(mode))
    subjects = ('omega', 'detron')
    subject_configs = {
        subject: _cross_individual_subject_config(config, subject)
        for subject in subjects
    }
    condition_correlations = {}
    source_paths = {}
    correlation_rows = []
    correlation_columns = [f'{subject} data' for subject in subjects]
    correlation_matrix = np.empty((len(subjects) * 2, len(subjects)), dtype=float)

    for i_model, model_subject in enumerate(subjects):
        for i_data, data_subject in enumerate(subjects):
            label = f'{model_subject}_model_on_{data_subject}_data'
            d_rollout_nonempty, d_shuf_nonempty, source_path = _load_cross_individual_nonempty_distances(
                subject_configs[model_subject], data_subject
            )
            model_corrs, shuffle_corrs = sessionwise_nonempty_rank_distance_correlations(
                d_rollout_nonempty, d_shuf_nonempty, label
            )
            condition_correlations[label] = model_corrs
            condition_correlations[f'{label}_shuffle'] = shuffle_corrs
            source_paths[label] = source_path
            correlation_matrix[i_model * 2, i_data] = np.mean(model_corrs)
            correlation_matrix[i_model * 2 + 1, i_data] = np.mean(shuffle_corrs)
        correlation_rows.extend((f'{model_subject} model', f'{model_subject} model shuffle'))

    condition_labels = [
        f'{model_subject}_model_on_{data_subject}_data'
        for model_subject in subjects
        for data_subject in subjects
    ]
    p_value_matrix = np.ones((len(condition_labels), len(condition_labels)), dtype=float)
    for i_condition, label_i in enumerate(condition_labels):
        for j_condition in range(i_condition + 1, len(condition_labels)):
            label_j = condition_labels[j_condition]
            test = stats.mannwhitneyu(
                condition_correlations[label_i],
                condition_correlations[label_j],
                alternative='two-sided',
            )
            p_value_matrix[i_condition, j_condition] = test.pvalue
            p_value_matrix[j_condition, i_condition] = test.pvalue

    model_vs_corresponding_shuffle_statistics = []
    for label in condition_labels:
        model_correlations = condition_correlations[label]
        shuffle_correlations = condition_correlations[f'{label}_shuffle']
        if model_correlations.shape != shuffle_correlations.shape:
            raise ValueError(
                f'Model and shuffle session-correlation shapes differ for {label}: '
                f'{model_correlations.shape} vs {shuffle_correlations.shape}'
            )
        test = stats.wilcoxon(model_correlations, shuffle_correlations, alternative='two-sided')
        model_vs_corresponding_shuffle_statistics.append({
            'condition': label,
            'n_sessions': int(model_correlations.shape[0]),
            'mean_model_correlation': float(np.mean(model_correlations)),
            'mean_shuffle_correlation': float(np.mean(shuffle_correlations)),
            'test_name': 'Wilcoxon signed-rank test, two-sided, paired session-wise Spearman correlations',
            'test_statistic': float(test.statistic),
            'p_value': float(test.pvalue),
        })

    output = {
        'analysis_unit': 'session',
        'tile_set': 'nonempty tiles only',
        'correlation_definition': (
            'For each session, the Spearman correlation between high-to-low attention rank and '
            'its rank-wise mean gaze-distance curve across samples, using only ranks supported '
            'by more than 10% of all samples; higher values indicate closer gaze for higher '
            'predicted attention.'
        ),
        'shuffle_definition': (
            'Within each sample, the nonempty-tile prediction ranks are randomly permuted before '
            'computing the rank-ordered gaze-distance vector.'
        ),
        'correlation_matrix': correlation_matrix.tolist(),
        'correlation_matrix_rows': correlation_rows,
        'correlation_matrix_columns': correlation_columns,
        'p_value_matrix': p_value_matrix.tolist(),
        'p_value_matrix_labels': condition_labels,
        'statistical_test': (
            'Two-sided Mann-Whitney U test on the session-wise Spearman correlation distributions; '
            'p values are uncorrected for the six pairwise comparisons.'
        ),
        'model_vs_corresponding_shuffle_statistics': model_vs_corresponding_shuffle_statistics,
        'p_value_underflow_note': (
            'A stored p value of 0.0 indicates numerical underflow in double precision '
            '(p < approximately 5e-324), not a mathematical p value of zero.'
        ),
        'source_paths': source_paths,
    }
    output_path = os.path.join(
        config.result_path,
        'cross_individual_nonempty_rank_distance_stats.json',
    )
    dump_json(output_path, output)
    print_labeled_matrix('Mean session-wise Spearman rank-distance correlation', correlation_matrix, correlation_rows, correlation_columns)
    print_labeled_matrix('Two-sided Mann-Whitney U p values', p_value_matrix, condition_labels, condition_labels)
    print('\nPaired model versus corresponding shuffle p values')
    for item in model_vs_corresponding_shuffle_statistics:
        print(f'{item["condition"]}: p={item["p_value"]:.6g} (n={item["n_sessions"]})')
    return output


def run_all_reusable_analysis(config=CONFIG, mode=DEFAULT_MODE, solvers=('feature_specific_weight',)):
    outputs = {
        'runtime': get_runtime(config),
        'correlations': analyze_correlations(config, mode=mode),
        'weightmaps': analyze_weightmaps(config, mode=mode),
        'multilinear': analyze_multilinear(config, mode=mode),
        'mean_bottomup': analyze_mean_bottomup(config, mode=mode),
        'linearized_l1': analyze_linearized_l1(config, mode=mode),
    }
    if config.subject == 'omega':
        outputs['cross_subject_distances'] = analyze_cross_subject_distances(config, mode=mode)
        outputs['human_model'] = analyze_human_model(config, mode=mode)
    outputs['alternative_models'] = analyze_alternative_models(config, mode=mode)
    outputs['reviewer_response'] = analyze_reviewer_response(config, mode=mode)
    outputs['solvers'] = {}
    for solver_name in solvers:
        outputs['solvers'][solver_name] = {
            'latentmaps': analyze_latentmaps(config, solver_name=solver_name, mode=mode),
            'condensed_model': analyze_condensed_model(config, solver_name=solver_name, mode=mode),
            'l2_reconpearsoncorr': analyze_l2_reconpearsoncorr(config, solver_name=solver_name, mode=mode),
            'dist_models': analyze_dist_models(config, solver_name=solver_name, mode=mode),
            'chunk_models': analyze_chunk_models(config, solver_name=solver_name, mode=mode),
        }
    return outputs

# In[4] analysis module: batch run reusable analysis
# Execute this cell manually when you want to run or load the full reusable analysis batch.
# The mode argument controls whether cached data are read or recomputed.
analysis_outputs = run_all_reusable_analysis(CONFIG, mode=DEFAULT_MODE, solvers=('feature_specific_weight',))

# In[5] plot function module: context that reads model-tagged caches

class AnalysisFigureContext(figure_impl.AnalysisFigureContext):
    def __init__(self, config=CONFIG, output_format='pdf', save=True, show=False):
        super().__init__(config=config, output_format=output_format, save=save, show=show)


def make_plot_context(config=CONFIG, output_format='pdf', save=True, show=False):
    return AnalysisFigureContext(config=config, output_format=output_format, save=save, show=show)


# In[6] plot function module: one function per plot cell/output
plot_cell08_learning_curves = figure_impl.plot_cell08_learning_curves
plot_cell09_modelperformance = figure_impl.plot_cell09_modelperformance
plot_cell10_examples = figure_impl.plot_cell10_examples
plot_cell11_correlation_statistics = figure_impl.plot_cell11_correlation_statistics
plot_cross_subject = figure_impl.plot_cross_subject
plot_cell12_nonempty_correlations = figure_impl.plot_cell12_nonempty_correlations
plot_cell13_crosscorr = figure_impl.plot_cell13_crosscorr
plot_cell14_saccade_probability = figure_impl.plot_cell14_saccade_probability
plot_cell15_human_model = figure_impl.plot_cell15_human_model
plot_cell16_rollout_components = figure_impl.plot_cell16_rollout_components
plot_cell17_linearized = figure_impl.plot_cell17_linearized
plot_cell18_mean_bottomup = figure_impl.plot_cell18_mean_bottomup
plot_cell19_maze_comp = figure_impl.plot_cell19_maze_comp
plot_cell20_l1_components = figure_impl.plot_cell20_l1_components
plot_cell21_l1_weight_by_value = figure_impl.plot_cell21_l1_weight_by_value
plot_cell22_manipulation = figure_impl.plot_cell22_manipulation
plot_cell23_patch_vs_object = figure_impl.plot_cell23_patch_vs_object
plot_cell24_example_weightmap = figure_impl.plot_cell24_example_weightmap
plot_cell25_map_corr = figure_impl.plot_cell25_map_corr
plot_cell26_condensed_recon_feature_specific_weight = figure_impl.plot_cell26_condensed_recon_feature_specific_weight
plot_cell27_recon_crosscorr_feature_specific_weight = figure_impl.plot_cell27_recon_crosscorr_feature_specific_weight
plot_cell28_l2_reconpearsoncorr_feature_specific_weight = figure_impl.plot_cell28_l2_reconpearsoncorr_feature_specific_weight
plot_cell29_alternative_models = figure_impl.plot_cell29_alternative_models
plot_cell29_alternative_models_boxplot = figure_impl.plot_cell29_alternative_models_boxplot
plot_cell30_slope_models = figure_impl.plot_cell30_slope_models
plot_cell31_mapnorm = figure_impl.plot_cell31_mapnorm
plot_cell32_scaling_factor_feature_specific_weight = figure_impl.plot_cell32_scaling_factor_feature_specific_weight
plot_cell33_shared_map_examples_feature_specific_weight = figure_impl.plot_cell33_shared_map_examples_feature_specific_weight
plot_cell34_latent_heuristics_feature_specific_weight = figure_impl.plot_cell34_latent_heuristics_feature_specific_weight
plot_cell35_chunk_example_feature_specific_weight = figure_impl.plot_cell35_chunk_example_feature_specific_weight
plot_cell36_dist_model_performance_feature_specific_weight = figure_impl.plot_cell36_dist_model_performance_feature_specific_weight
plot_cell37_chunk_model_performance_feature_specific_weight = figure_impl.plot_cell37_chunk_model_performance_feature_specific_weight
plot_cell38_reviewer_examples_feature_specific_weight = figure_impl.plot_cell38_reviewer_examples_feature_specific_weight
plot_cell39_reviewer_accuracy = figure_impl.plot_cell39_reviewer_accuracy
PLOT_FUNCTIONS = figure_impl.PLOT_FUNCTIONS




def plot_named(name, ctx=None):
    if ctx is None:
        ctx = make_plot_context(CONFIG)
    return figure_impl.plot_named(name, ctx)


# In[7] plot module: create plot context
if RUN_PLOT_CELLS:
    plot_ctx = make_plot_context(CONFIG, output_format='pdf', save=True, show=False)


###====================================================
###        cells below can be run indepedently
###====================================================
# In[8] plot module: learning curves
# Output files: learning_curves-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell08_learning_curves(plot_ctx)

# In[9] plot module: model performance
# Output files: modelperformance-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell09_modelperformance(plot_ctx)

# In[10] plot module: example attention maps
# Output files: cell06_example_eye10_frame642-{subject}.{format}; cell06_example_eye10_frame643-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell10_examples(plot_ctx)

# In[11] plot module: correlation statistics
# Output files: cell07_distance_curve-{subject}.{format}; cell07_correlation_distribution-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell11_correlation_statistics(plot_ctx)

# In[12] plot module: nonempty-patch correlations
# Output files: modelperformance_noemp-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell12_nonempty_correlations(plot_ctx)

# In[13] plot module: cross-correlation
# Output files: crosscorr-{subject}.{format}; crosscorr-violin-{subject}.{format}; crosscorr_stats-{subject}.json
if RUN_PLOT_CELLS:
    plot_cell13_crosscorr(plot_ctx)

# In[14] plot module: saccade probability
# Output files: sacprob1-{subject}.{format}; sacprob2-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell14_saccade_probability(plot_ctx)

# In[15] plot module: human-model comparison
# Output files: human_model_corr-{subject}.{format}; human_model_similarity_boxplot-{subject}.{format}; human_model_comparison-{subject}.{format}; human_model_similarity_boxplot_stats-{subject}.json; human_model_distance_boxplot_stats-{subject}.json
if RUN_PLOT_CELLS:
    plot_cell15_human_model(plot_ctx)

# In[16] plot module: rollout components
# Output files: cell12_rollout_components_hist-{subject}.{format}; cell12_rollout_components_ratio-{subject}.{format}; decompose_reconcorr-{subject}.{format}; decompose_reconcorr_nonemp-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell16_rollout_components(plot_ctx)

# In[17] plot module: linearized model
# Output files: linearizedmodel_learningcurve-{subject}.{format}; linearizedmodel_acc_head0-{subject}.{format}; linearizedmodel_acc_head1-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell17_linearized(plot_ctx)

# In[18] plot module: layer 1 mean attention
# Output files: l1meanattn_head1-{subject}.{format}; l1meanattn_head0-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell18_mean_bottomup(plot_ctx)

# In[19] plot module: layer 1 maze component heatmaps
# Output files: l1mazecomp_heatmap_head0-{subject}.{format}; l1mazecomp_heatmap_head1-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell19_maze_comp(plot_ctx)

# In[20] plot module: layer 1 attention components
# Output files: l1mazecomp_head0-{subject}.{format}; l1mazecomp_head1-{subject}.{format}; l1attnW_head0-{subject}.{format}; l1attnW_head1-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell20_l1_components(plot_ctx)

# In[21] plot module: layer 1 value weights
# Output files: l1attnW_ftmodel_head0-{subject}.{format}; l1attnW_ftmodel_head1-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell21_l1_weight_by_value(plot_ctx)

# In[22] plot module: layer 2 manipulation
# Output files: manipulation_head1-{subject}.{format}; manipulation_head1_violin-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell22_manipulation(plot_ctx)

# In[23] plot module: patch versus object attention
# Output files: pattn_vs_oattn_head0-{subject}.{format}; pattn_vs_oattn_head1-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell23_patch_vs_object(plot_ctx)

# In[24] plot module: feature-map reconstruction examples
# Output files: exampleweightmap_compare_J10D2H0F{01,02,05,08,10,11}-{subject}_feature_specific_weight.{format}; exampleweightmap_latentmap_J10D2H0-{subject}_feature_specific_weight.{format}; exampleweightmap_parameters_J10D2H0-{subject}_feature_specific_weight.json
if RUN_PLOT_CELLS:
    plot_cell24_example_weightmap(plot_ctx)

# In[25] plot module: shared-map correlation
# Output files: mapcorr_head0-{subject}.{format}; mapcorr_head1-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell25_map_corr(plot_ctx)

# In[26] plot module: condensed-model distance reconstruction
# Output files: condensed_model_distcurve-{subject}_feature_specific_weight.{format}; condensed_model_distcurve_sessionwise-{subject}_feature_specific_weight.{format}; condensed_model_distcurve_sessionwise_stats-{subject}_feature_specific_weight.json
if RUN_PLOT_CELLS:
    plot_cell26_condensed_recon_feature_specific_weight(plot_ctx)

# In[27] plot module: condensed-model gaze cross-correlation
# Output files: recon_crosscorr-{subject}_feature_specific_weight.{format}; recon_crosscorr-violin-{subject}_feature_specific_weight.{format} (includes matched original Cat0); recon_crosscorr_stats-{subject}_feature_specific_weight.json
if RUN_PLOT_CELLS:
    plot_cell27_recon_crosscorr_feature_specific_weight(plot_ctx)

# In[28] plot module: L2 reconstructed attention Pearson distributions
# Required cache: run analyze_l2_reconpearsoncorr(CONFIG, solver_name='feature_specific_weight', mode='recompute')
# Output files: l2_reconpearsoncorr_alltiles_h{1,2}-{subject}_feature_specific_weight.{format}; l2_reconpearsoncorr_nonempty_h{1,2}-{subject}_feature_specific_weight.{format}
if RUN_PLOT_CELLS:
    plot_cell28_l2_reconpearsoncorr_feature_specific_weight(plot_ctx)

# In[29] plot module: alternative object-attention models
# Output files: alternative_patchattn_models-{subject}.{format}; alternative_patchattn_models_boxplot-{subject}.{format}; alternative_patchattnmodels_pairwise_stats-{subject}.json
if RUN_PLOT_CELLS:
    plot_cell29_alternative_models(plot_ctx)
    plot_cell29_alternative_models_boxplot(plot_ctx)

# In[30] plot module: slope-model comparison
# Output files: slope_models_comparison-head0-{subject}.{format}; slope_models_comparison-head1-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell30_slope_models(plot_ctx)

# In[31] plot module: shared-map norm and correlation
# Output files: mapnorm_vs_mapcorr_scatter_head0-{subject}.{format}; mapnorm_vs_mapcorr_scatter_head1-{subject}.{format}; cell26_mapcorr_combined-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell31_mapnorm(plot_ctx)

# In[32] plot module: scaling factor versus reward
# Output files: scaling_factor_vs_reward_H{0,1}-{subject}_feature_specific_weight.{format}
if RUN_PLOT_CELLS:
    plot_cell32_scaling_factor_feature_specific_weight(plot_ctx)

# In[33] plot module: shared-map examples
# Output files: exampleweightmap_J{10,20,33}D2H{0,1}F{00,01,02,04,07,09,11,15,16,17,19,22,24,26}-{subject}_feature_specific_weight.{format}; examplesharedtmap_J{10,20,33}D2H{0,1}-{subject}_feature_specific_weight.{format}
if RUN_PLOT_CELLS:
    plot_cell33_shared_map_examples_feature_specific_weight(plot_ctx)

# In[34] plot module: distance-heuristic shared-map examples
# Output files: {e,d,m}dist_recon_sharedmap_J10D2H{0,1}-{subject}_feature_specific_weight.{format}
if RUN_PLOT_CELLS:
    plot_cell34_latent_heuristics_feature_specific_weight(plot_ctx)

# In[35] plot module: chunk-model shared-map examples
# Output files: example_chunkmodel_sharedmap_n{8,32}_head{0,1}-{subject}_feature_specific_weight.{format}
if RUN_PLOT_CELLS:
    plot_cell35_chunk_example_feature_specific_weight(plot_ctx)

# In[36] plot module: distance-model correlation
# Output files: distcorr-{subject}_feature_specific_weight.{format}; distcorr_stats-{subject}_feature_specific_weight.json
if RUN_PLOT_CELLS:
    plot_cell36_dist_model_performance_feature_specific_weight(plot_ctx)

# In[37] plot module: chunk-model correlation
# Output files: chunkcorr-{subject}_feature_specific_weight.{format}; chunkcorr_stats-{subject}_feature_specific_weight.json
if RUN_PLOT_CELLS:
    plot_cell37_chunk_model_performance_feature_specific_weight(plot_ctx)

# In[38] plot module: reviewer reconstruction examples
# Output files: cell33_recon_eye{10,3}_frame{642,228,222}-{subject}_feature_specific_weight.{format}; cell33_original_eye{10,3}_frame{642,228,222}-{subject}_feature_specific_weight.{format}
if RUN_PLOT_CELLS:
    plot_cell38_reviewer_examples_feature_specific_weight(plot_ctx)

# In[39] plot module: reviewer reconstruction accuracy
# Output files: cell34_reviewer_accuracy-{subject}.{format}
if RUN_PLOT_CELLS:
    plot_cell39_reviewer_accuracy(plot_ctx)


# In[40] reviewer statistics: cross-individual session-wise nonempty rank-distance correlations
# Output file: cross_individual_nonempty_rank_distance_stats.json
if CONFIG.subject == 'omega':
    cross_individual_stats = compute_cross_individual_nonempty_rank_distance_stats(
        CONFIG,
        mode=DEFAULT_MODE,
    )

# In[]
if __name__ == '__main__':
    print('main.py loaded. Edit CONFIG, then call analysis or plot functions from cells.')
