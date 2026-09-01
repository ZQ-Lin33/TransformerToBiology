# -*- coding: utf-8 -*-
"""Registered figure pipeline for the refactored analysis outputs."""

import json
import logging
from typing import Callable, Dict, List, Optional, Sequence

import matplotlib
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import StrMethodFormatter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from analyses import *


matplotlib.rcParams['font.family'] = 'Arial'
matplotlib.rcParams['font.sans-serif'] = ['Arial']


CodePath = os.path.dirname(os.path.abspath(__file__))
RootPath = os.path.dirname(CodePath)
DataPath = os.path.join(RootPath, 'data')


def _resolve_project_path(path):
    if path is None or os.path.isabs(path):
        return path
    return os.path.abspath(os.path.join(RootPath, path))


FIGURE_MODEL_FILES = {
    'omega': (
        '140sess_2layers_focalloss_64d2h_noEmbLN_0768b_fn.pkl',
        '140sess_2layers_focalloss_64d2h_linearLN_0768b_fn.pkl',
    ),
    'detron': (
        '125sess_2layers_focalloss_48d2h_noEmbLN_0768b_fn.pkl',
        '125sess_2layers_focalloss_48d2h_linearLN_0768b_fn.pkl',
    ),
}


FIGURE_CACHE_RECOMPUTE_PARAMS = {
    'mean_bottomupattn': 'recompute_mean_bottomup',
    'linearized_l1_corr': 'recompute_linearized_l1',
    'human_model_twoframe_nonmaze_pacman_excluded_partner_matched_boxplot': 'recompute_human_model',
    'condensed_model_recon': 'recompute_condensed_model',
    'condensed_model_crosscorr': 'recompute_condensed_model',
    'condensed_model_recon_aver_then_fit': 'recompute_condensed_model_aver_then_fit',
    'condensed_model_crosscorr_aver_then_fit': 'recompute_condensed_model_aver_then_fit',
    'alternative_patchattnmodels': 'recompute_alternative_models',
    'alternative_patchattnmodels_v2_corrected': 'recompute_alternative_models',
    'dist_recon_models': 'recompute_dist_models',
    'dist_recon_models_samplewise': 'recompute_dist_models',
    'dist_recon_models_aver_then_fit': 'recompute_dist_models_aver_then_fit',
    'chunk_recon_models': 'recompute_chunk_models',
    'chunk_recon_models_samplewise': 'recompute_chunk_models',
    'chunk_recon_models_aver_then_fit': 'recompute_chunk_models_aver_then_fit',
    'reviewer_response': 'recompute_reviewer_response',
}


@dataclass(frozen=True)


class FigureContext:
    def __init__(
        self,
        subject='omega',
        device='cuda',
        output_format='pdf',
        save=True,
        show=False,
        result_dir=None,
        model_files=None,
        model_path=None,
        intermediate_data_path=None,
    ):
        if device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA was requested but torch.cuda.is_available() is False')
        if subject not in FIGURE_MODEL_FILES and model_files is None:
            raise ValueError(f'Unsupported subject: {subject}')
        matplotlib.rcParams['pdf.fonttype'] = 42
        matplotlib.rcParams['ps.fonttype'] = 42
        matplotlib.rcParams['pdf.use14corefonts'] = False
        matplotlib.rcParams['svg.fonttype'] = 'none'
        matplotlib.rcParams['font.family'] = 'Arial'
        matplotlib.rcParams['font.sans-serif'] = ['Arial']
        logging.getLogger('fontTools.subset').setLevel(logging.WARNING)
        self.subject = subject
        self.device = device
        self.output_format = output_format
        self.save = save
        self.show = show
        self.model_files = model_files if model_files is not None else FIGURE_MODEL_FILES[subject]
        self.model_path = (
            _resolve_project_path(model_path)
            if model_path is not None else os.path.join(DataPath, f'{subject}_models')
        )
        self.eyedata_path = os.path.join(DataPath, f'{subject}_eyedata')
        self.gamedata_path = os.path.join(DataPath, f'{subject}_gamedata')
        self.jsdata_path = os.path.join(DataPath, f'{subject}_joystickdata')
        self.intermediate_data_path = _resolve_project_path(intermediate_data_path)
        if self.intermediate_data_path is None:
            self.intermediate_data_path = os.path.join(DataPath, f'intermediate_data_reorg_{self.model_files[0][26:31]}')
        self.result_path = _resolve_project_path(result_dir)
        if self.result_path is None:
            self.result_path = os.path.join(RootPath, f'results_reorg_{self.model_files[0][26:31]}')

        self._cache = {}

    def _required_file(self, path, recompute_param=None):
        if not os.path.exists(path):
            hint = ''
            if recompute_param is not None:
                cli_flag = '--recompute-' + recompute_param.replace('recompute_', '').replace('_', '-')
                hint = (
                    '\nMissing cached data. Generate it with main_new.py by setting '
                    f'SCRIPT_DEFAULTS["{recompute_param}"] = True, or run the CLI with {cli_flag}.'
                )
            raise FileNotFoundError(
                f'{path}{hint}'
            )
        return path

    def _load_pickle(self, path, recompute_param=None):
        path = self._required_file(path, recompute_param=recompute_param)
        print(f'loading {path}')
        with open(path, 'rb') as f:
            return pickle.load(f)

    def _required_model_file(self, path):
        if not os.path.exists(path):
            raise FileNotFoundError(
                f'{path}\n'
                f'Model file is missing under model_path={os.path.dirname(path)}. '
                'Check the model_path argument and the configured model file names.'
            )
        return path

    def _cache_path(self, name):
        return os.path.join(self.intermediate_data_path, f'{name}_{self.subject}.pkl')

    def _cross_subject_cache_path(self, data_subject):
        return os.path.join(self.intermediate_data_path, f'cross_subject_distance_{self.subject}_on_{data_subject}.pkl')

    @property
    def fns_eye(self):
        if 'fns_eye' not in self._cache:
            self._cache['fns_eye'] = os.listdir(self.eyedata_path)
        return self._cache['fns_eye']

    @property
    def fns_board(self):
        if 'fns_board' not in self._cache:
            self._cache['fns_board'] = os.listdir(self.gamedata_path)
        return self._cache['fns_board']

    @property
    def fns_js(self):
        if 'fns_js' not in self._cache:
            self._cache['fns_js'] = os.listdir(self.jsdata_path)
        return self._cache['fns_js']

    @property
    def splits(self):
        if 'splits' not in self._cache:
            split_csv = os.path.join(self.model_path, f'data_split_{self.subject}.csv')
            train_files, validate_files, test_files = load_split_for_files(
                self.fns_board, split_csv, subject=self.subject, strict=True
            )
            self._cache['splits'] = (
                filenames_to_session_indices(self.fns_board, train_files),
                filenames_to_session_indices(self.fns_board, validate_files),
                filenames_to_session_indices(self.fns_board, test_files),
            )
        return self._cache['splits']

    @property
    def model_bundle(self):
        if 'model_bundle' in self._cache:
            return self._cache['model_bundle']
        m1, m2 = self.model_files
        load_file = self._required_model_file(os.path.join(self.model_path, m1))
        with open(load_file, 'rb') as file:
            log, state_dict, configs = pickle.load(file)
        configs['device'] = self.device
        model = visual2action_3(configs).to(self.device)
        model.load_state_dict(state_dict)
        model.eval()

        model_ln = None
        configs_ln = None
        log_ln = None
        if m2 is not None:
            load_file = self._required_model_file(os.path.join(self.model_path, m2))
            with open(load_file, 'rb') as file:
                log_ln, state_dict, configs_ln = pickle.load(file)
            configs_ln['device'] = self.device
            model_ln = visual2action_3_linearLN(configs_ln).to(self.device)
            model_ln.load_state_dict(state_dict, strict=False)
            model_ln.eval()
        self._cache['model_bundle'] = (model, model_ln, configs, configs_ln, log, log_ln)
        return self._cache['model_bundle']

    @property
    def model(self):
        return self.model_bundle[0]

    @property
    def model_ln(self):
        return self.model_bundle[1]

    @property
    def configs(self):
        return self.model_bundle[2]

    @property
    def configs_ln(self):
        return self.model_bundle[3]

    @property
    def log(self):
        return self.model_bundle[4]

    @property
    def log_ln(self):
        return self.model_bundle[5]

    @property
    def sample0(self):
        if 'sample0' not in self._cache:
            self._cache['sample0'] = prepare_data(0, self.gamedata_path, '', device=self.device)
        return self._cache['sample0']

    @property
    def geometry(self):
        if 'geometry' not in self._cache:
            s_gpu = self.sample0[6]
            junc_labels, junctions = assign_junction_labels(s_gpu)
            juncs = np.flipud(np.array(junctions)).T
            pac_tile = generate_walkable_map(s_gpu)[2:34].astype(int)
            walkable = pac_tile.copy()
            walkable[13:17, 13:15] = 1
            self._cache['geometry'] = (juncs, pac_tile, walkable)
        return self._cache['geometry']

    @property
    def walkable(self):
        return self.geometry[2]

    @property
    def results(self):
        if 'results' not in self._cache:
            path = os.path.join(self.intermediate_data_path, f"results_{self.subject}{self.configs['patch_emb_dim']}d.pkl")
            payload = self._load_pickle(path, recompute_param='recompute_corr')
            keys = [
                'd_rollout', 'd_shuf', 'd_rollout_nonempty', 'd_shuf_nonempty',
                'd_top5_time', 't_js', 'corr_rollout', 'all_terms', 'Ar_all',
                'A_all', 'manip_corrs', 'nonempty_tok',
            ]
            self._cache['results'] = dict(zip(keys, payload))
        return self._cache['results']

    @property
    def weightmaps(self):
        if 'weightmaps' not in self._cache:
            AttnWeightMap, AttnMazeComp = self._load_pickle(self._cache_path('maze_obj_weightmap'), recompute_param='recompute_weightmap')
            patchID, p, attnWM, attnWM_nospatial, attnWM_nospatial_mean = derive_weightmap_features(
                AttnWeightMap, AttnMazeComp, self.walkable, self.configs
            )
            self._cache['weightmaps'] = {
                'AttnWeightMap': AttnWeightMap,
                'AttnMazeComp': AttnMazeComp,
                'patchID': patchID,
                'p': p,
                'attnWM': attnWM,
                'attnWM_nospatial': attnWM_nospatial,
                'attnWM_nospatial_mean': attnWM_nospatial_mean,
            }
        return self._cache['weightmaps']

    @property
    def model_paras(self):
        if 'model_paras' not in self._cache:
            model_paras, rcc, rcco = self._load_pickle(self._cache_path('multilinearmodel_of_PatchAttn'), recompute_param='recompute_multilinear')
            self._cache['model_paras'] = (model_paras, rcc, rcco)
        return self._cache['model_paras']

    @property
    def latentmaps(self):
        if 'latentmaps' not in self._cache:
            recon_sharemapWM, W_feat, B_feat = self._load_pickle(self._cache_path('latentmaps'), recompute_param='recompute_bilinear')
            self._cache['latentmaps'] = (recon_sharemapWM, W_feat, B_feat)
        return self._cache['latentmaps']

    @property
    def latentmaps_aver_then_fit(self):
        if 'latentmaps_aver_then_fit' not in self._cache:
            recon_sharemapWM, W_feat, B_feat = self._load_pickle(
                self._cache_path('latentmaps_aver_then_fit'),
                recompute_param='recompute_aver_then_fit',
            )
            self._cache['latentmaps_aver_then_fit'] = (recon_sharemapWM, W_feat, B_feat)
        return self._cache['latentmaps_aver_then_fit']

    def objattn(self, dataset):
        key = f'objattn_{dataset}'
        if key not in self._cache:
            self._cache[key] = self._load_pickle(
                os.path.join(self.intermediate_data_path, f'objattn_{self.subject}_{dataset}.pkl'),
                recompute_param='recompute_weightmap',
            )
        return self._cache[key]

    def figure_cache(self, name):
        if name not in self._cache:
            if name not in FIGURE_CACHE_RECOMPUTE_PARAMS:
                raise KeyError(f'No recompute parameter is registered for figure cache: {name}')
            recompute_param = FIGURE_CACHE_RECOMPUTE_PARAMS[name]
            self._cache[name] = self._load_pickle(self._cache_path(name), recompute_param=recompute_param)
        return self._cache[name]

    def emit(self, fig, filename):
        paths = []
        stem, _ = os.path.splitext(filename)
        filename = f'{stem}.{self.output_format}'
        if self.save:
            os.makedirs(self.result_path, exist_ok=True)
            out = os.path.join(self.result_path, filename)
            fig.savefig(out, dpi=300)
            paths.append(out)
            print(f'saved {out}')
        if self.show:
            plt.show()
        plt.close(fig)
        return paths

    def emit_json(self, payload, filename):
        if not self.save:
            return []
        os.makedirs(self.result_path, exist_ok=True)
        stem, _ = os.path.splitext(filename)
        out = os.path.join(self.result_path, f'{stem}.json')
        with open(out, 'w', encoding='utf-8') as f:
            json.dump(payload, f, indent=2)
        print(f'saved {out}')
        return [out]

    def cross_subject_results(self, data_subject=None):
        if data_subject is None:
            data_subject = 'detron' if self.subject == 'omega' else 'omega'
        key = f'cross_subject_{data_subject}'
        if key not in self._cache:
            self._cache[key] = self._load_pickle(
                self._cross_subject_cache_path(data_subject),
                recompute_param='recompute_cross_subject',
            )
        return self._cache[key]


def _axis_ticks(fig, x_size=None, y_size=None):
    for ax in fig.axes:
        if x_size is not None:
            ax.tick_params(axis='x', labelsize=x_size)
        if y_size is not None:
            ax.tick_params(axis='y', labelsize=y_size)


def _to_jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {k: _to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_jsonable(v) for v in x]
    return x


def _pooled_distance_matrix(distance_by_session):
    arrays = [np.asarray(x) for x in distance_by_session if len(x) > 0]
    if len(arrays) == 0:
        raise ValueError('No distance samples are available for cell07 statistics')
    return np.vstack(arrays)


def _spearman_per_distance_vector(distance_vectors, label):
    corrs = []
    for i, vector in enumerate(distance_vectors):
        vector = np.asarray(vector, dtype=float).ravel()
        if vector.shape[0] < 2:
            corrs.append(np.nan)
            continue
        if not np.all(np.isfinite(vector)):
            raise ValueError(f'Non-finite distance values in {label} sample {i}')
        corrs.append(stats.spearmanr(np.arange(vector.shape[0]), np.flip(vector)).statistic)
    return np.asarray(corrs, dtype=float)


def _samplewise_spearman_summary(distance_vectors, shuffle_vectors, label):
    corr = _spearman_per_distance_vector(distance_vectors, f'{label}_model')
    corr_shuf = _spearman_per_distance_vector(shuffle_vectors, f'{label}_shuffle')
    if corr.shape != corr_shuf.shape:
        raise ValueError(f'Spearman vector shape mismatch for {label}: {corr.shape} vs {corr_shuf.shape}')
    valid = np.isfinite(corr) & np.isfinite(corr_shuf)
    corr = corr[valid]
    corr_shuf = corr_shuf[valid]
    if corr.shape[0] == 0:
        raise ValueError(f'No valid samplewise Spearman correlations for {label}')
    test = stats.wilcoxon(corr, corr_shuf, alternative='two-sided')
    std = np.std(corr, ddof=1) if corr.shape[0] > 1 else 0.0
    sem = std / np.sqrt(corr.shape[0])
    return {
        'mean': float(np.mean(corr)),
        'sem': float(sem),
        'std': float(std),
        'random_mean': float(np.mean(corr_shuf)),
        'test_name': 'Wilcoxon signed-rank test, two-sided, paired samplewise Spearman correlation',
        'p_value': float(test.pvalue),
    }


def _sessionwise_spearman_summary(distance_by_session, shuffle_by_session, label):
    if len(distance_by_session) != len(shuffle_by_session):
        raise ValueError(
            f'Distance and shuffle session counts differ for {label}: '
            f'{len(distance_by_session)} vs {len(shuffle_by_session)}'
        )
    session_dist = []
    session_shuf = []
    for i_sess, (dist, shuf) in enumerate(zip(distance_by_session, shuffle_by_session)):
        dist = np.asarray(dist, dtype=float)
        shuf = np.asarray(shuf, dtype=float)
        if dist.shape != shuf.shape:
            raise ValueError(
                f'Distance and shuffle session shapes differ for {label} session {i_sess}: '
                f'{dist.shape} vs {shuf.shape}'
            )
        if dist.ndim != 2:
            raise ValueError(f'Expected 2D session distance matrix for {label} session {i_sess}, got {dist.shape}')
        if dist.shape[0] == 0 or dist.shape[1] < 2:
            continue
        session_dist.append(dist.mean(0))
        session_shuf.append(shuf.mean(0))

    corr = _spearman_per_distance_vector(session_dist, f'{label}_session_model')
    corr_shuf = _spearman_per_distance_vector(session_shuf, f'{label}_session_shuffle')
    valid = np.isfinite(corr) & np.isfinite(corr_shuf)
    corr = corr[valid]
    corr_shuf = corr_shuf[valid]
    if corr.shape[0] == 0:
        raise ValueError(f'No valid sessionwise Spearman correlations for {label}')
    test = stats.wilcoxon(corr, corr_shuf, alternative='two-sided')
    std = np.std(corr, ddof=1) if corr.shape[0] > 1 else 0.0
    sem = std / np.sqrt(corr.shape[0])
    shuffle_std = np.std(corr_shuf, ddof=1) if corr_shuf.shape[0] > 1 else 0.0
    shuffle_sem = shuffle_std / np.sqrt(corr_shuf.shape[0])
    return {
        'n_sessions': int(corr.shape[0]),
        'mean': float(np.mean(corr)),
        'sem': float(sem),
        'std': float(std),
        'shuffle_mean': float(np.mean(corr_shuf)),
        'shuffle_sem': float(shuffle_sem),
        'shuffle_std': float(shuffle_std),
        'paired_difference_mean': float(np.mean(corr - corr_shuf)),
        'model_correlations': corr,
        'shuffle_correlations': corr_shuf,
        'test_name': 'Wilcoxon signed-rank test, two-sided, paired sessionwise Spearman correlation',
        'test_statistic': float(test.statistic),
        'p_value': float(test.pvalue),
    }


def _flatten_paired_distance_vectors(distance_by_session, shuffle_by_session, label):
    if len(distance_by_session) != len(shuffle_by_session):
        raise ValueError(
            f'Distance and shuffle session counts differ for {label}: '
            f'{len(distance_by_session)} vs {len(shuffle_by_session)}'
        )
    vectors = []
    shuffle_vectors = []
    for i_sess, (session_dist, session_shuf) in enumerate(zip(distance_by_session, shuffle_by_session)):
        if len(session_dist) != len(session_shuf):
            raise ValueError(
                f'Distance and shuffle sample counts differ for {label} session {i_sess}: '
                f'{len(session_dist)} vs {len(session_shuf)}'
            )
        for i_sample, (dist, shuf) in enumerate(zip(session_dist, session_shuf)):
            dist = np.asarray(dist, dtype=float).ravel()
            shuf = np.asarray(shuf, dtype=float).ravel()
            if dist.shape != shuf.shape:
                raise ValueError(
                    f'Distance and shuffle sample shapes differ for {label} '
                    f'session {i_sess} sample {i_sample}: {dist.shape} vs {shuf.shape}'
                )
            if dist.shape[0] < 2:
                continue
            vectors.append(dist)
            shuffle_vectors.append(shuf)
    if len(vectors) == 0:
        raise ValueError(f'No distance samples with at least two ranks for {label}')
    return vectors, shuffle_vectors


def _distance_curve_stats(d_rollout, d_shuf, label):
    pooled_dist = _pooled_distance_matrix(d_rollout)
    pooled_shuf = _pooled_distance_matrix(d_shuf)
    if pooled_dist.shape != pooled_shuf.shape:
        raise ValueError(f'Distance and shuffle shapes differ for {label}: {pooled_dist.shape} vs {pooled_shuf.shape}')

    session_curve = np.flip(np.array([np.asarray(x).mean(0) for x in d_rollout]).mean(0))
    session_shuffle_curve = np.flip(np.array([np.asarray(x).mean(0) for x in d_shuf]).mean(0))
    sample_curve = np.flip(pooled_dist.mean(0))
    sample_shuffle_curve = np.flip(pooled_shuf.mean(0))
    curve_payload = {
        'label': label,
        'n_samples': int(pooled_dist.shape[0]),
        'n_ranks': int(pooled_dist.shape[1]),
        'session_weighted_curve_high_to_low': session_curve,
        'session_weighted_shuffle_curve_high_to_low': session_shuffle_curve,
        'samplewise_curve_high_to_low': sample_curve,
        'samplewise_shuffle_curve_high_to_low': sample_shuffle_curve,
    }
    stats_payload = _samplewise_spearman_summary(pooled_dist, pooled_shuf, label)
    stats_payload['sessionwise'] = _sessionwise_spearman_summary(d_rollout, d_shuf, label)
    return curve_payload, stats_payload


def _nonempty_spearman_stats(d_rollout_nonempty, d_shuf_nonempty, label):
    vectors, shuffle_vectors = _flatten_paired_distance_vectors(d_rollout_nonempty, d_shuf_nonempty, label)
    return _samplewise_spearman_summary(vectors, shuffle_vectors, label)


def _half_violin_boxplot(
    ax, data, labels, palette, width=0.85, violin_side='left', positions=None, line_scale=1.0,
):
    cleaned = []
    for i, values in enumerate(data):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.shape[0] == 0:
            raise ValueError(f'No finite values for half violin category {labels[i]!r}')
        cleaned.append(values)

    if positions is None:
        positions = np.arange(len(cleaned), dtype=float)
    else:
        positions = np.asarray(positions, dtype=float)
        if positions.shape != (len(cleaned),):
            raise ValueError('positions must contain one value for each half violin category')
    if line_scale <= 0:
        raise ValueError(f'line_scale must be positive, got {line_scale}')
    violin_parts = ax.violinplot(
        cleaned, positions=positions, widths=width, showmeans=False,
        showmedians=False, showextrema=False
    )
    if violin_side not in ('left', 'right'):
        raise ValueError(f'violin_side must be "left" or "right", got {violin_side!r}')
    for pos, body, color in zip(positions, violin_parts['bodies'], palette):
        for path in body.get_paths():
            vertices = path.vertices
            if violin_side == 'left':
                vertices[:, 0] = np.minimum(vertices[:, 0], pos)
            else:
                vertices[:, 0] = np.maximum(vertices[:, 0], pos)
        body.set_facecolor(color)
        body.set_edgecolor('0.10')
        body.set_linewidth(3.2 * line_scale)
        body.set_alpha(1)
        body.set_zorder(2)

    box_offset = width * 0.22
    box_positions = positions + box_offset if violin_side == 'left' else positions - box_offset
    box = ax.boxplot(
        cleaned, positions=box_positions, widths=width * 0.27, patch_artist=True,
        showfliers=False, manage_ticks=False, whis=(5, 95)
    )
    for patch, color in zip(box['boxes'], palette):
        patch.set_facecolor(color)
        patch.set_alpha(1)
        patch.set_edgecolor('0.1')
        patch.set_linewidth(2.8 * line_scale)
        patch.set_zorder(4)
    for key in ('whiskers', 'caps', 'medians'):
        for artist in box[key]:
            artist.set_color('0.1')
            artist.set_linewidth((2.2 if key != 'medians' else 3.2) * line_scale)
            artist.set_zorder(5)

    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_xlim(positions[0] - width * 0.75, positions[-1] + width * 0.75)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2.2 * line_scale)
    ax.spines['bottom'].set_linewidth(2.2 * line_scale)
    ax.yaxis.set_ticks_position('left')
    ax.xaxis.set_ticks_position('bottom')
    ax.tick_params(axis='y', which='major', left=True, right=False, length=7, width=2.0 * line_scale, direction='out')
    ax.tick_params(axis='x', which='major', bottom=True, top=False, length=6, width=2.0 * line_scale, direction='out')
    return ax


def _bin_component_ratios_by_count(*components, bin_size=10):
    arrays = [np.asarray(component, dtype=float) for component in components]
    lengths = {array.shape[0] for array in arrays}
    if len(lengths) != 1:
        raise ValueError(f'Component lengths differ: {sorted(lengths)}')
    n = arrays[0].shape[0]
    if bin_size <= 1:
        return np.arange(n), arrays
    edges = np.arange(0, n, bin_size)
    x = np.append(edges, n)
    binned = []
    for array in arrays:
        values = np.array([array[start:min(start + bin_size, n)].mean() for start in edges])
        binned.append(np.append(values, values[-1]))
    return x, binned


def _nice_integer_ticks(max_value, target_intervals=4):
    max_value = int(np.ceil(max_value))
    if max_value <= 0:
        return [0]
    raw_step = max_value / target_intervals
    magnitude = 10 ** np.floor(np.log10(raw_step))
    for multiplier in (1, 2, 5, 10):
        step = int(multiplier * magnitude)
        if raw_step <= step:
            break
    ticks = np.arange(0, max_value + 1, step, dtype=int)
    if ticks.shape[0] < 3:
        ticks = np.array([0, int(np.round(max_value / 2)), max_value], dtype=int)
    return ticks


def _hist_limits_and_ticks(values, bins, x_right=1.0, x_left_step=0.05):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    positive = finite[finite > 0]
    if positive.shape[0] == 0:
        raise ValueError('Cannot set histogram x-limit because no positive finite values are available')
    x_left = float(_floor_to_step(np.nanmin(positive), x_left_step))
    x_left = round(x_left, 10)
    counts, _ = np.histogram(finite, bins=bins, range=(x_left, x_right))
    y_top = int(np.ceil(np.nanmax(counts) / 1000) * 1000)
    if y_top <= 0:
        y_top = 1000
    return x_left, x_right, [0, y_top / 2, y_top]


def _floor_to_step(value, step):
    return np.floor(value / step) * step


def _require_ln(ctx):
    require_model_ln(ctx.model_ln)
    return ctx.model_ln


def plot_cell04_learning_curves(ctx):
    models = os.listdir(ctx.model_path)
    fig, ax = plt.subplots(1, 2, figsize=(20, 6))
    for m in tqdm(models):
        if '_early' in m:
            with open(os.path.join(ctx.model_path, m), 'rb') as file:
                log, _, configs = pickle.load(file)
            n_head = configs['num_heads']
            n_dim = configs['patch_emb_dim']
            n_layer = configs['n_layers']
            ch = n_head / 4
            cd = n_dim / 128
            cl = n_layer / 6
            ax[0].plot([np.mean(x) for x in getattr(log, 'train-acc')], c=[ch, cd, cl])
            ax[1].plot(log.accuracy, c=[ch, cd, cl], label=f'{n_layer}l{n_dim}d{n_head}h')
    _axis_ticks(fig, 30, 30)
    plt.legend(loc='center left', bbox_to_anchor=(1.05, 0.5), fontsize=20)
    return ctx.emit(fig, f'learning_curves-{ctx.subject}.svg')


def _test_set_accuracy(model, states, actions, batch_size=256):
    """Evaluate one action model on the subject-specific held-out split."""
    if states.shape[0] != actions.shape[0]:
        raise ValueError(
            f'Test states/actions have inconsistent sample counts: '
            f'{states.shape[0]} versus {actions.shape[0]}'
        )

    was_training = model.training
    model.eval()
    correct = 0
    n_samples = states.shape[0]
    with torch.inference_mode():
        for start in range(0, n_samples, batch_size):
            stop = min(start + batch_size, n_samples)
            logits, _ = model((states[start:stop], actions[start:stop].long()))
            correct += (logits.argmax(1) == actions[start:stop].long()).sum().item()
    if was_training:
        model.train()
    return correct / n_samples


def plot_cell05_modelperformance(ctx):
    layers_refactored = [1, 2, 3, 6]
    dims_refactored = [12, 24, 48, 64]
    heads_refactored = [1, 2, 4]
    layer_to_i = {x: i for i, x in enumerate(layers_refactored)}
    dim_to_i = {x: i for i, x in enumerate(dims_refactored)}
    head_to_i = {x: i for i, x in enumerate(heads_refactored)}
    models_refactored = [x for x in os.listdir(ctx.model_path) if 'noEmbLN_0768b' in x and 'fn' in x]
    accs = np.full((len(layers_refactored), len(dims_refactored), len(heads_refactored)), np.nan)

    # `ctx.splits` resolves split CSV filenames against the current board files.
    # This prevents any reliance on directory ordering when selecting held-out data.
    _, _, test_sess = ctx.splits
    _, _, _, _, _, _, test_states, test_actions = prepare_concat_data(
        test_sess, '', ctx.gamedata_path, del_index=None, device=ctx.device
    )
    for m in tqdm(models_refactored):
        if 'fn' in m and 'focalloss' in m:
            with open(os.path.join(ctx.model_path, m), 'rb') as file:
                _, state_dict, configs = pickle.load(file)
            n_head = configs['num_heads']
            n_dim = configs['patch_emb_dim']
            n_layer = configs['n_layers']
            if n_layer not in layer_to_i or n_dim not in dim_to_i or n_head not in head_to_i:
                continue
            configs['device'] = ctx.device
            test_model = visual2action_3(configs).to(ctx.device)
            test_model.load_state_dict(state_dict)
            accs[layer_to_i[n_layer], dim_to_i[n_dim], head_to_i[n_head]] = _test_set_accuracy(
                test_model, test_states, test_actions
            )
            del test_model

    layer_colors = {
        1: lambda i: [i / 5 + 0.3, i / 100 * 10, i / 100 * 10],
        2: lambda i: [i / 100 * 10, i / 5 + 0.3, i / 100 * 10],
        3: lambda i: [i / 100 * 20, i / 100 * 20, i / 100 * 23 + 0.25],
        6: lambda i: [i / 4 + 0.25, i / 4 + 0.25, 0],
    }
    fig = plt.figure(figsize=[16, 14])
    x_model_dims = np.arange(len(dims_refactored))
    for i_layer, n_layer in enumerate(layers_refactored):
        for i_head, n_head in enumerate(heads_refactored):
            acc = accs[i_layer, :, i_head]
            if np.all(np.isnan(acc)):
                continue
            alpha = 1 if n_layer == 2 and n_head == 2 else 0.3
            plt.plot(x_model_dims, acc, c=layer_colors[n_layer](i_head),
                     lw=12, markersize=75, marker='.', alpha=alpha, label=f'{n_layer}L{n_head}H')
    fig.axes[0].tick_params(axis='x', labelsize=40)
    fig.axes[0].tick_params(axis='y', labelsize=40)
    fig.axes[0].set_xticks(x_model_dims)
    fig.axes[0].set_xticklabels(dims_refactored)
    plt.legend(loc='center left', bbox_to_anchor=(1.05, 0.5), fontsize=20)
    return ctx.emit(fig, f'modelperformance-{ctx.subject}.svg')


def plot_cell06_examples(ctx):
    if ctx.subject != 'omega':
        print('cell06 skipped: original example cell is omega-only')
        return []
    paths = []
    action_dict = {0: 'down', 1: 'left', 2: 'right', 3: 'up'}
    for i_eyefile, frame_range in [(10, range(642, 644))]:
        fn = ctx.fns_eye[i_eyefile]
        i_boardfile = np.where([fn[:18] in x for x in ctx.fns_board])[0][0]
        _, _, board_inds, _, _, _, s_, a_ = prepare_data(i_boardfile, '', ctx.gamedata_path, device=ctx.device)
        board_inds = np.array(board_inds)
        with open(os.path.join(ctx.eyedata_path, fn), 'rb') as f:
            eyes, df_ind = pickle.load(f)
        eyex, eyey = eyes.T
        for i in frame_range:
            vector_ind = np.where(df_ind == board_inds[i][1])[0][0]
            eyes_ = sample_eyes(eyex, eyey, vector_ind, 3, 'monkey', tol=0.7)
            if eyes_ is None:
                raise ValueError(f'No valid eye samples for example frame {i}')
            dat1 = s_[i:i + 1], a_[i:i + 1].long()
            R1 = deformat(generate_attnrollout(ctx.model, dat1))
            plot_game_state(dat1, hold_on=True)
            plot_overlayed_attn_eye(dat1, R1, ctx.configs, eyes=eyes_, vmin=None, vmax=None)
            fig = plt.gcf()
            pred = action_dict[ctx.model([s_[i:i + 1], a_[i:i + 1]])[0].argmax(1)[0].item()]
            gt = action_dict[a_[i].item()]
            fig.suptitle(f'predict: {pred}; ground truth: {gt}')
            paths.extend(ctx.emit(fig, f'cell06_example_eye{i_eyefile}_frame{i}-{ctx.subject}.svg'))
    return paths


def plot_cell07_correlation_statistics(ctx):
    d_rollout = ctx.results['d_rollout']
    d_shuf = ctx.results['d_shuf']
    curve_payload, stats_payload = _distance_curve_stats(d_rollout, d_shuf, f'{ctx.subject}_within_subject')
    d_by_patches = np.array([np.array(x).mean(0) for x in d_rollout])
    dshuf_by_patches = np.array([np.array(x).mean(0) for x in d_shuf])
    paths = []
    fig = plt.figure(figsize=(16, 10))
    plt.xscale('log')
    for i in range(d_by_patches.shape[0]):
        plt.plot(np.arange(d_by_patches.shape[1]) + 1, np.flip(d_by_patches[i, :]), alpha=0.15, color=[.53, .7, .75], lw=5)
    plt.plot(np.arange(dshuf_by_patches.shape[1]) + 1, np.flip(dshuf_by_patches.mean(0)), alpha=.8, color=[.2, .2, .3], lw=10)
    plt.plot(np.arange(d_by_patches.shape[1]) + 1, np.flip(d_by_patches.mean(0)), alpha=1, color=[.53, .7, .75], lw=10)

    _axis_ticks(fig, 50, 50)
    fig.axes[0].grid(True)
    paths.extend(ctx.emit(fig, f'cell07_distance_curve-{ctx.subject}.svg'))
    paths.extend(ctx.emit_json(_to_jsonable(stats_payload), f'cell07_samplewise_stats-{ctx.subject}.json'))

    pooled_dist = np.vstack([np.array(x) for x in d_rollout])
    pooled_shuf = np.vstack([np.array(x) for x in d_shuf])
    corr = [stats.spearmanr(np.arange(pooled_dist.shape[1]), np.flip(x)).statistic for x in pooled_dist]
    corrshuf = [stats.spearmanr(np.arange(pooled_shuf.shape[1]), np.flip(x)).statistic for x in pooled_shuf]
    fig = plt.figure(figsize=(16, 12))
    plt.axvline(0, color='#123a41', linestyle='--', linewidth=6, label='Mean')
    plt.hist(corrshuf, 100, color=[.9, 0.6, 0.65], alpha=0.7)
    plt.hist(corr, 100, color=[0.2, 0.6, 0.65], alpha=0.8)
    _axis_ticks(fig, 40, 40)
    paths.extend(ctx.emit(fig, f'cell07_correlation_distribution-{ctx.subject}.svg'))
    return paths


def plot_cell07_cross_subject(ctx):
    other_subject = 'detron' if ctx.subject == 'omega' else 'omega'
    payload = ctx.cross_subject_results(other_subject)
    if payload['model_subject'] != ctx.subject or payload['data_subject'] != other_subject:
        raise ValueError(
            f'Cross-subject cache mismatch: expected {ctx.subject}_on_{other_subject}, '
            f'got {payload["model_subject"]}_on_{payload["data_subject"]}'
        )
    curve_payload, stats_payload = _distance_curve_stats(
        payload['d_rollout'], payload['d_shuf'],
        f'{ctx.subject}_model_on_{other_subject}_data'
    )
    d_by_patches = np.array([np.array(x).mean(0) for x in payload['d_rollout']])
    dshuf_by_patches = np.array([np.array(x).mean(0) for x in payload['d_shuf']])
    paths = []
    fig = plt.figure(figsize=(16, 10))
    plt.xscale('log')
    for i in range(d_by_patches.shape[0]):
        plt.plot(np.arange(d_by_patches.shape[1]) + 1, np.flip(d_by_patches[i, :]), alpha=0.15, color=[.64, .55, .78], lw=5)
    plt.plot(np.arange(dshuf_by_patches.shape[1]) + 1, np.flip(dshuf_by_patches.mean(0)), alpha=.8, color=[.2, .2, .3], lw=7)
    plt.plot(np.arange(d_by_patches.shape[1]) + 1, np.flip(d_by_patches.mean(0)), alpha=1, color=[.64, .55, .78], lw=12)
    plt.plot(np.arange(d_by_patches.shape[1]) + 1, curve_payload['samplewise_shuffle_curve_high_to_low'], alpha=.85,
             color=[.35, .35, .42], lw=4, linestyle='--')
    plt.plot(np.arange(d_by_patches.shape[1]) + 1, curve_payload['samplewise_curve_high_to_low'], alpha=1,
             color=[.48, .28, .72], lw=6, linestyle='--')
    _axis_ticks(fig, 50, 50)
    paths.extend(ctx.emit(fig, f'cell07_distance_curve-{ctx.subject}_model_on_{other_subject}_data.svg'))
    paths.extend(ctx.emit_json(_to_jsonable(stats_payload), f'cell07_samplewise_stats-{ctx.subject}_model_on_{other_subject}_data.json'))
    if 'd_rollout_nonempty' not in payload or 'd_shuf_nonempty' not in payload:
        raise ValueError(
            'Cross-subject cache does not include non-empty distance data. '
            'Set recompute_cross_subject=True or pass --recompute-cross-subject to regenerate it.'
        )
    noemp_stats = _nonempty_spearman_stats(
        payload['d_rollout_nonempty'], payload['d_shuf_nonempty'],
        f'{ctx.subject}_model_on_{other_subject}_data_nonempty'
    )
    paths.extend(ctx.emit_json(
        _to_jsonable(noemp_stats),
        f'modelperformance_noemp_samplewise_stats-{ctx.subject}_model_on_{other_subject}_data.json',
    ))
    return paths




def plot_cell08_nonempty_correlations(ctx):
    d_rollout_nonempty = ctx.results['d_rollout_nonempty']
    d_shuf_nonempty = ctx.results['d_shuf_nonempty']
    samplewise_stats = _nonempty_spearman_stats(
        d_rollout_nonempty, d_shuf_nonempty,
        f'{ctx.subject}_within_subject_nonempty'
    )
    _validate_paired_nonempty_distances(
        d_rollout_nonempty, d_shuf_nonempty, f'{ctx.subject}_within_subject_nonempty'
    )
    n_show = _global_nonempty_rank_limit(
        d_rollout_nonempty, f'{ctx.subject}_within_subject_nonempty_model'
    )
    n_show_shuffle = _global_nonempty_rank_limit(
        d_shuf_nonempty, f'{ctx.subject}_within_subject_nonempty_shuffle'
    )
    if n_show != n_show_shuffle:
        raise ValueError(
            f'Model and shuffle global nonempty-rank limits differ for {ctx.subject}: '
            f'{n_show} vs {n_show_shuffle}'
        )
    session_curves = _sessionwise_nonempty_rank_curves(
        d_rollout_nonempty, f'{ctx.subject}_within_subject_nonempty_model', n_show
    )
    session_shuffle_curves = _sessionwise_nonempty_rank_curves(
        d_shuf_nonempty, f'{ctx.subject}_within_subject_nonempty_shuffle', n_show
    )
    stats_payload = {
        'samplewise': samplewise_stats,
        'sessionwise': _sessionwise_rank_curve_statistics(
            session_curves, session_shuffle_curves, f'{ctx.subject}_within_subject_nonempty'
        ),
    }
    paths = []
    fig = plt.figure(figsize=(16, 10))
    ax = fig.gca()
    x = np.arange(n_show) + 1
    # ax.set_xscale('log')
    for curve in session_curves:
        ax.plot(x, curve, alpha=0.15, color=[.53, .7, .75], lw=5)
    ax.plot(x, np.nanmean(session_shuffle_curves, axis=0), alpha=.8, color=[.2, .2, .3], lw=10)
    ax.plot(x, np.nanmean(session_curves, axis=0), alpha=1, color=[.53, .7, .75], lw=10)
    _axis_ticks(fig, 50, 50)
    ax.grid(True)
    paths.extend(ctx.emit(fig, f'modelperformance_noemp-{ctx.subject}.svg'))
    paths.extend(ctx.emit_json(_to_jsonable(stats_payload), f'modelperformance_noemp_stats-{ctx.subject}.json'))
    return paths


def _paired_boxplot_stats(values, category_labels, analysis_unit, test_name):
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or values.shape[0] != len(category_labels):
        raise ValueError(
            f'Expected values shaped ({len(category_labels)}, n_pairs), got {values.shape}'
        )
    if values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError(f'At least two categories and two paired observations are required, got {values.shape}')
    if not np.all(np.isfinite(values)):
        raise ValueError('Boxplot values must be finite for paired statistical testing')

    comparisons = []
    for left_index in range(values.shape[0] - 1):
        for right_index in range(left_index + 1, values.shape[0]):
            difference = values[left_index] - values[right_index]
            test = stats.wilcoxon(
                values[left_index], values[right_index], alternative='two-sided'
            )
            comparisons.append({
                'comparison': f'{category_labels[left_index]}_vs_{category_labels[right_index]}',
                'paired': True,
                'n_pairs': int(values.shape[1]),
                'n_nonzero_differences': int(np.count_nonzero(difference)),
                'difference_definition': f'{category_labels[left_index]} - {category_labels[right_index]}',
                'mean_difference': float(np.mean(difference)),
                'median_difference': float(np.median(difference)),
                'std_difference': float(np.std(difference, ddof=1)),
                'test_name': test_name,
                'test_statistic': float(test.statistic),
                'p_value': float(test.pvalue),
            })

    return {
        'analysis_unit': analysis_unit,
        'categories': {
            label: {
                'mean': float(np.mean(values[index])),
                'median': float(np.median(values[index])),
                'std': float(np.std(values[index], ddof=1)),
            }
            for index, label in enumerate(category_labels)
        },
        'comparisons': comparisons,
    }


ALTERNATIVE_MODEL_LABELS = {
    1: 'exponential_discount',
    2: 'linear_discount',
    3: 'overlap_specific_gain',
    4: 'tilewise_max_object',
    5: 'feature_specific_linear',
    6: 'constant_gain',
    7: 'soft_weighted_object',
}
ALTERNATIVE_MODEL_PLOT_ORDER = np.array([6, 4, 1, 2, 3, 5, 7]) - 1


def _alternative_model_pairwise_stats(rcco):
    values = np.asarray(rcco, dtype=float)
    expected_model_count = len(ALTERNATIVE_MODEL_LABELS)
    if values.ndim != 3 or values.shape[:2] != (expected_model_count, 2):
        raise ValueError(
            f'Expected original-attention correlations shaped ({expected_model_count}, 2, n_test_samples), got {values.shape}'
        )
    if values.shape[2] < 2:
        raise ValueError(f'At least two test samples are required, got {values.shape[2]}')
    if not np.all(np.isfinite(values)):
        raise ValueError('Original-attention correlations contain non-finite values')

    output = {
        'analysis_unit': 'head-specific test sample',
        'head_handling': 'the two heads are combined; each paired observation is one head in one test sample',
        'model_ids': list(ALTERNATIVE_MODEL_LABELS),
        'model_labels': [ALTERNATIVE_MODEL_LABELS[model] for model in ALTERNATIVE_MODEL_LABELS],
        'difference_definition': 'row model mean correlation - column model mean correlation',
        'p_value_definition': 'two-sided paired Wilcoxon signed-rank test of row versus column model scores',
    }
    scores = values.reshape(expected_model_count, -1)
    difference = scores.mean(axis=1)[:, None] - scores.mean(axis=1)[None, :]
    p_value = np.ones((expected_model_count, expected_model_count), dtype=float)
    for model_a in range(expected_model_count - 1):
        for model_b in range(model_a + 1, expected_model_count):
            test = stats.wilcoxon(scores[model_a], scores[model_b], alternative='two-sided')
            p_value[model_a, model_b] = test.pvalue
            p_value[model_b, model_a] = test.pvalue
    output['difference'] = difference
    output['p_value'] = p_value
    return output


def _crosscorr_pairwise_stats(cross_correlations, category_labels=('Cat0', 'Cat1', 'Cat2')):
    values = np.asarray(cross_correlations, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError(f'Expected cross-correlations shaped (n_categories >= 2, n_samples), got {values.shape}')
    if len(category_labels) != values.shape[0]:
        raise ValueError(f'Expected {values.shape[0]} category labels, got {category_labels!r}')
    if values.shape[1] < 2:
        raise ValueError(f'At least two paired samples are required, got {values.shape[1]}')
    if not np.all(np.isfinite(values)):
        raise ValueError('Cross-correlation values must all be finite for paired statistical testing')

    comparisons = []
    for compared_index in range(1, values.shape[0]):
        difference = values[0] - values[compared_index]
        test = stats.wilcoxon(values[0], values[compared_index], alternative='two-sided')
        comparisons.append({
            'comparison': f'{category_labels[0]}_vs_{category_labels[compared_index]}',
            'paired': True,
            'n_pairs': int(values.shape[1]),
            'difference_definition': f'{category_labels[0]} - {category_labels[compared_index]}',
            'mean_difference': float(np.mean(difference)),
            'median_difference': float(np.median(difference)),
            'std_difference': float(np.std(difference, ddof=1)),
            'sem_difference': float(np.std(difference, ddof=1) / np.sqrt(values.shape[1])),
            'test_name': 'Wilcoxon signed-rank test, two-sided, paired samplewise cross-correlation',
            'test_statistic': float(test.statistic),
            'p_value': float(test.pvalue),
        })

    return {
        'analysis_unit': 'sample',
        'categories': {
            label: {
                'mean': float(np.mean(values[index])),
                'median': float(np.median(values[index])),
                'std': float(np.std(values[index], ddof=1)),
                'sem': float(np.std(values[index], ddof=1) / np.sqrt(values.shape[1])),
            }
            for index, label in enumerate(category_labels)
        },
        'comparisons': comparisons,
    }


def plot_cell09_crosscorr(ctx):
    corr_rollout = ctx.results['corr_rollout']
    crss_corr = np.array([np.concatenate([np.array(x[i]) for x in corr_rollout]) for i in range(3)])
    paths = []
    fig = plt.figure(figsize=(8, 12))
    plt.bar(np.arange(3), crss_corr.mean(1), color='#84aeb9')
    plt.bar(np.arange(1, 2), crss_corr.mean(1)[1], color='#6a6b7f')
    plt.bar(np.arange(2, 3), crss_corr.mean(1)[2], color='#6a6b7f')
    plt.errorbar(np.arange(3), crss_corr.mean(1), crss_corr.std(1) / np.sqrt(crss_corr.shape[1] - 1),
                 linestyle='', color='black', linewidth=10, mec=[1, 0, 0], mew=100)
    fig.axes[0].tick_params(axis='x', labelsize=40)
    fig.axes[0].tick_params(axis='y', labelsize=40)
    fig.axes[0].set_xticks([0, 1, 2])
    fig.axes[0].set_yticks([0, .25, .5, .75, 1])
    paths.extend(ctx.emit(fig, f'crosscorr-{ctx.subject}.svg'))

    sns.set_theme(style='white', context='talk', palette='pastel')
    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(111)
    _half_violin_boxplot(
        ax, [crss_corr[i] for i in range(3)], ['Cat0', 'Cat1', 'Cat2'],
        ['#84aeb9', '#8a8b9f', '#8a8b9f']
    )
    ax.tick_params(axis='x', labelsize=40)
    ax.tick_params(axis='y', labelsize=40)
    ax.set_xticks([0, 1, 2])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_ylim([0,1])
    paths.extend(ctx.emit(fig, f'crosscorr-violin-{ctx.subject}.svg'))
    paths.extend(ctx.emit_json(
        _to_jsonable(_crosscorr_pairwise_stats(crss_corr)),
        f'crosscorr_stats-{ctx.subject}.json',
    ))
    return paths


def plot_cell10_saccade_probability(ctx):
    d_top5 = np.concatenate(ctx.results['d_top5_time'], axis=1)
    t_js = np.concatenate(ctx.results['t_js'])
    d_thres = 3
    pr = np.nanmean(d_top5 < d_thres, axis=1)
    pr_se = np.sqrt(((pr * (1 - pr)) / d_top5.shape[1]))
    M = 32
    mu = np.linspace(-pr.shape[1], 0, M)
    sigma = 16
    Phi = np.array([gaussian_basis(np.arange(-pr.shape[1], 0), mu_i, sigma) for mu_i in mu]).T
    T = np.arange(-pr.shape[1], 0) / 60
    w = np.linalg.pinv(Phi).dot(pr.T)
    clr = ['a95056', '50809c', '69bd84', 'eaa564', 'dfc571']
    paths = []
    fig = plt.figure(figsize=(6, 4))
    for i in range(5):
        plt.fill_between(T, pr[i] - pr_se[i], pr[i] + pr_se[i], color='#' + clr[i], alpha=0.3)
        plt.plot(T, pr[i], label=f'rank {i + 1} patch', linewidth=4, color='#' + clr[i])
    _axis_ticks(fig, 20, 20)
    ax = fig.axes[0]
    ax.set_xlabel('Time (s)', fontsize=24)
    ax.set_ylabel('Gaze probability', fontsize=24)
    ax.tick_params(
        axis='both', which='major', bottom=True, top=False, left=True, right=False,
        length=7, width=1.8, direction='out',
    )
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')
    ax.grid(False)
    plt.axvline(x=-np.median(t_js / 60), linestyle=':', color=[.2, .2, .2], linewidth=3)
    plt.legend(fontsize=18, loc='center left', bbox_to_anchor=(1.05, 0.5))
    paths.extend(ctx.emit(fig, f'sacprob1-{ctx.subject}.svg'))

    fig = plt.figure(figsize=(3, 4))
    cen_idx = np.abs(np.arange(-pr.shape[1], 0) / 60 + np.median(t_js / 60)).argmin()
    t_idx = np.arange(cen_idx - 36, cen_idx + 36)
    for i in range(5):
        plt.fill_between(T[t_idx], pr[i][t_idx] - pr_se[i][t_idx], pr[i][t_idx] + pr_se[i][t_idx],
                         color='#' + clr[i], alpha=0.3)
        plt.plot(T[t_idx], pr[i][t_idx], label=f'rank {i + 1} patch', linewidth=4, color='#' + clr[i])
    for i in range(5):
        plt.scatter(T[t_idx[(Phi @ w[:, i:i + 1])[t_idx].argmax()]],
                    (Phi @ w[:, i:i + 1])[t_idx].max() + 0.02, marker='v', color='#' + clr[i], s=100)
    plt.axvline(x=-np.median(t_js / 60), linestyle=':', color=[.2, .2, .2], linewidth=3)
    _axis_ticks(fig, 20, 20)
    ax = fig.axes[0]
    ax.set_xlabel('Time (s)', fontsize=24)
    ax.set_ylabel('Gaze probability', fontsize=24)
    ax.tick_params(
        axis='both', which='major', bottom=True, top=False, left=True, right=False,
        length=7, width=1.8, direction='out',
    )
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')
    ax.grid(False)
    plt.xlim((T[t_idx[0]], T[t_idx[-1]]))
    paths.extend(ctx.emit(fig, f'sacprob2-{ctx.subject}.svg'))
    return paths


def plot_cell11_human_model(ctx):
    if ctx.subject != 'omega':
        print('cell11 skipped: original human-model cell is omega-only')
        return []
    cache = ctx.figure_cache('human_model_twoframe_nonmaze_pacman_excluded_partner_matched_boxplot')
    dist_h = cache['dist_h']
    n_sub = cache['n_sub']
    jacsim_combine = np.asarray(cache['heatmap_similarity'])
    expected_shape = (n_sub + 2, n_sub + 2)
    if jacsim_combine.shape != expected_shape:
        raise ValueError(
            f'Expected human-model heatmap shape {expected_shape}, got {jacsim_combine.shape}'
        )
    paths = []
    fig, ax = plt.subplots(figsize=[6, 6])
    upper_triangle_mask = np.triu(
        np.ones_like(jacsim_combine, dtype=bool),
        k=0,
    )
    ax = sns.heatmap(
        jacsim_combine,
        annot=False,
        vmin=0,
        vmax=0.52,
        mask=upper_triangle_mask,
        square=True,
        ax=ax,
    )
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=15)
    paths.extend(ctx.emit(fig, f'human_model_corr-{ctx.subject}.svg'))

    similarity_boxplot = cache['similarity_boxplot']
    similarity_labels = ['Human-human', 'Human-model', 'Human-random']
    try:
        similarity_values = np.asarray([
            similarity_boxplot['human_human'],
            similarity_boxplot['human_model'],
            similarity_boxplot['human_random'],
        ], dtype=float)
        similarity_statewise = np.asarray([
            similarity_boxplot['statewise']['human_human'],
            similarity_boxplot['statewise']['human_model'],
            similarity_boxplot['statewise']['human_random'],
        ], dtype=float)
    except KeyError as error:
        raise ValueError(f'Human-model cache is missing similarity-boxplot data: {error}') from error
    if similarity_values.ndim != 2 or similarity_values.shape[0] != len(similarity_labels):
        raise ValueError(f'Invalid similarity-boxplot shape: {similarity_values.shape}')
    if similarity_statewise.ndim != 2 or similarity_statewise.shape[0] != len(similarity_labels):
        raise ValueError(f'Invalid statewise similarity-boxplot shape: {similarity_statewise.shape}')

    fig, ax = plt.subplots(figsize=[8, 5])
    similarity_colors = ['#b75d4a', '#3b82a0', '#858585']
    _half_violin_boxplot(
        ax,
        [similarity_values[index] for index in range(len(similarity_labels))],
        similarity_labels,
        similarity_colors,
        positions=np.arange(1, len(similarity_labels) + 1, dtype=float),
        line_scale=0.8,
    )
    ax.set_ylabel('Jaccard similarity')
    ax.set_ylim(-0.055, 1.03)
    paths.extend(ctx.emit(fig, f'human_model_similarity_boxplot-{ctx.subject}.svg'))
    paths.extend(ctx.emit_json(
        _to_jsonable(_paired_boxplot_stats(
            similarity_statewise,
            similarity_labels,
            'state; each value averages 90 directed focal-human/partner-human comparisons',
            'Wilcoxon signed-rank test, two-sided, paired statewise Jaccard similarity',
        )),
        f'human_model_similarity_boxplot_stats-{ctx.subject}.json',
    ))

    fig, ax = plt.subplots(figsize=[8, 5])
    dist_mat = np.asarray(dist_h)
    participant_means = np.column_stack([
        dist_mat[:, :n_sub].mean(0),
        dist_mat[:, n_sub:2 * n_sub].mean(0),
        dist_mat[:, 2 * n_sub:3 * n_sub].mean(0),
    ])
    labels = ['Model', 'Human', 'Random']
    columns = [1, 0, 2]
    colors = ['#3b82a0', '#b75d4a', '#858585']
    x = np.arange(len(labels))
    plot_values = [participant_means[:, column] for column in columns]
    boxplot = ax.boxplot(
        plot_values,
        positions=x,
        widths=0.58,
        patch_artist=True,
        showfliers=False,
        showmeans=True,
        meanprops={
            'marker': 'o',
            'markerfacecolor': 'black',
            'markeredgecolor': 'black',
            'markersize': 6,
            'zorder': 6,
        },
        medianprops={'color': 'black', 'linewidth': 2.2},
        boxprops={'edgecolor': 'black', 'linewidth': 2.0},
        whiskerprops={'color': 'black', 'linewidth': 2.0},
        capprops={'color': 'black', 'linewidth': 2.0},
    )
    for box, color in zip(boxplot['boxes'], colors):
        box.set_facecolor(color)
        box.set_alpha(0.8)
    rng = np.random.default_rng(20260823)
    for group_index, color in enumerate(colors):
        jitter = rng.uniform(-0.075, 0.075, size=n_sub)
        ax.scatter(
            x[group_index] + jitter,
            plot_values[group_index],
            color=color,
            edgecolor='white',
            linewidth=1.1,
            s=58,
            zorder=5,
        )
    ax.set_xticks(x, labels)
    ax.set_ylabel('Mean distance to gaze')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_linewidth(2.0)
    ax.spines['bottom'].set_linewidth(2.0)
    ax.tick_params(axis='x', labelsize=20, width=2.0, length=7)
    ax.tick_params(axis='y', labelsize=20, width=2.0, length=7)
    paths.extend(ctx.emit(fig, f'human_model_comparison-{ctx.subject}.svg'))
    paths.extend(ctx.emit_json(
        _to_jsonable(_paired_boxplot_stats(
            np.asarray(plot_values),
            labels,
            'participant; each value is the mean over all valid eye samples',
            'Wilcoxon signed-rank test, two-sided, paired participant mean gaze distance',
        )),
        f'human_model_distance_boxplot_stats-{ctx.subject}.json',
    ))
    return paths


def plot_cell12_rollout_components(ctx):
    all_comp = np.concatenate(ctx.results['all_terms'])
    clr = ['#e0b46f', '#9a535d', '#537b93']
    paths = []
    fig, ax = plt.subplots(1, 3, figsize=(16, 3))
    panel_name = ['product', 'attn(1)', 'attn(2)']
    for i, p in enumerate(ax):
        counts, _, _ = p.hist(all_comp[:, i], 100, color=clr[i], edgecolor='none', linewidth=0)
        p.set_title(panel_name[i], fontsize=20)
        p.set_xlim(0, 0.8)
        y_top = int(np.ceil(np.nanmax(counts) / 200) * 200)
        p.set_yticks([0, y_top / 2, y_top])
        p.set_xticks([0, 0.4, 0.8])
        p.grid(True, axis='both', color='0.85', linewidth=1.2)
        p.tick_params(axis='both', which='major', labelsize=22, length=6, width=1.6, direction='out')
        for tick_label in p.get_xticklabels() + p.get_yticklabels():
            tick_label.set_fontweight('bold')
    fig.subplots_adjust(wspace=0.35)
    paths.extend(ctx.emit(fig, f'cell12_rollout_components_hist-{ctx.subject}.svg'))

    norm_ratio = all_comp.T / all_comp.T.sum(0, keepdims=True)
    sort_i = norm_ratio[1, :].argsort()
    fig = plt.figure(figsize=(10, 4))
    product = norm_ratio[0, sort_i]
    attn1 = norm_ratio[1, sort_i]
    attn2 = norm_ratio[2, sort_i]
    x, (product, attn1, attn2) = _bin_component_ratios_by_count(product, attn1, attn2, bin_size=10)
    plt.fill_between(x, 0, product, color=clr[0], alpha=1, step='post')
    plt.fill_between(x, product, product + attn2, color=clr[2], alpha=1, step='post')
    plt.fill_between(x, product + attn2, product + attn2 + attn1, color=clr[1], alpha=1, step='post')
    plt.xlim(x[0], x[-1])
    plt.ylim(0, 1)
    plt.margins(x=0, y=0)
    ratio_ax = fig.axes[0]
    ratio_ax.set_xticks(_nice_integer_ticks(x[-1], target_intervals=4))
    ratio_ax.set_yticks([0, 0.5, 1.0])
    ratio_ax.xaxis.set_ticks_position('bottom')
    ratio_ax.yaxis.set_ticks_position('left')
    ratio_ax.tick_params(
        axis='both', which='major', bottom=True, top=False, left=True, right=False,
        labelsize=28, length=7, width=1.8, direction='out'
    )
    for tick_label in ratio_ax.get_xticklabels() + ratio_ax.get_yticklabels():
        tick_label.set_fontweight('bold')
    paths.extend(ctx.emit(fig, f'cell12_rollout_components_ratio-{ctx.subject}.svg'))

    reconAR = np.concatenate(ctx.results['A_all']).sum(1)
    oriAR = np.concatenate(ctx.results['Ar_all'])
    recon_corr = [np.corrcoef(x, y)[0, 1] for x, y in zip(reconAR, oriAR)]
    fig = plt.figure(figsize=(4, 10))
    x_left, x_right, y_ticks = _hist_limits_and_ticks(recon_corr, bins=100)
    plt.hist(recon_corr, 100, range=(x_left, x_right), color='#4f6f88', edgecolor='none', linewidth=0)
    plt.xlim(x_left, x_right)
    _axis_ticks(fig, 40, 40)
    fig.axes[0].set_yticks(y_ticks)
    fig.axes[0].set_xticks([x_left, x_right])
    fig.axes[0].xaxis.set_ticks_position('bottom')
    fig.axes[0].yaxis.set_ticks_position('left')
    fig.axes[0].tick_params(
        axis='both', which='major', bottom=True, top=False, left=True, right=False,
        length=7, width=1.8, direction='out'
    )
    fig.axes[0].spines['top'].set_visible(False)
    fig.axes[0].spines['right'].set_visible(False)
    paths.extend(ctx.emit(fig, f'decompose_reconcorr-{ctx.subject}.svg'))

    netok = [x for y in ctx.results['nonempty_tok'] for x in y]
    recon_corr = [np.corrcoef(x[i - 1], y[i - 1])[0, 1] for x, y, i in zip(reconAR, oriAR, netok)]
    fig = plt.figure(figsize=(4, 10))
    x_left, x_right, y_ticks = _hist_limits_and_ticks(recon_corr, bins=50)
    plt.hist(recon_corr, 50, range=(x_left, x_right), color='#4f6f88', edgecolor='none', linewidth=0)
    plt.xlim(x_left, x_right)
    _axis_ticks(fig, 40, 40)
    fig.axes[0].set_yticks(y_ticks)
    fig.axes[0].set_xticks([x_left, x_right])
    fig.axes[0].xaxis.set_ticks_position('bottom')
    fig.axes[0].yaxis.set_ticks_position('left')
    fig.axes[0].tick_params(
        axis='both', which='major', bottom=True, top=False, left=True, right=False,
        length=7, width=1.8, direction='out'
    )
    fig.axes[0].spines['top'].set_visible(False)
    fig.axes[0].spines['right'].set_visible(False)
    paths.extend(ctx.emit(fig, f'decompose_reconcorr_nonemp-{ctx.subject}.svg'))
    return paths


def plot_cell13_linearized(ctx):
    _require_ln(ctx)
    paths = []
    fig = plt.figure()
    plt.plot([np.mean(x) for x in ctx.log_ln.train_loss])
    plt.plot(ctx.log_ln.test_loss)
    paths.extend(ctx.emit(fig, f'linearizedmodel_learningcurve-{ctx.subject}.svg'))
    l1_corr = ctx.figure_cache('linearized_l1_corr')
    for h in range(2):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.hist(np.array(l1_corr[h]), 100)
        ax.tick_params(axis='both', labelsize=20)
        paths.extend(ctx.emit(fig, f'linearizedmodel_acc_head{h}-{ctx.subject}.svg'))
    return paths


def plot_cell14_mean_bottomup(ctx):
    mean_cache = ctx.figure_cache('mean_bottomupattn')
    if not isinstance(mean_cache, dict) or mean_cache.get('version') != 3:
        raise ValueError(
            'mean_bottomupattn cache is not version 3 and cannot provide full-resolution values for both heads across all 16 features. '
            'Run analyze_mean_bottomup(CONFIG, mode="recompute") to regenerate it.'
        )
    attn_mean = np.asarray(mean_cache['attn_mean_by_head'])
    attn_values = mean_cache['attn_values_by_head']
    if attn_mean.shape != (2, 16) or len(attn_values) != 2 or any(len(x) != 16 for x in attn_values):
        raise ValueError(
            'mean_bottomupattn version 3 cache has an invalid head-by-feature layout; '
            'run analyze_mean_bottomup(CONFIG, mode="recompute").'
        )
    sort_by_value = np.array([7, 8, 11, 12, 10, 14, 0, 3, 1, 6, 5, 13, 9, 2, 4, 15])
    actual_value = [2, 3, 4, 5, 8, 8, 8, 12, 17]
    paths = []

    def draw_boxplot(ax, values_by_feature):
        box = ax.boxplot(
            [np.asarray(values_by_feature[i_feat]) for i_feat in sort_by_value],
            positions=np.arange(16), widths=0.55, patch_artist=True, showfliers=False,
            showmeans=True,
            boxprops={'facecolor': '#d7e4e7', 'edgecolor': '#9db6bd', 'linewidth': 1.1},
            medianprops={'color': [0.1,0.3,0.4], 'linewidth': 1.5},
            meanprops={
                'marker': 'o', 'markerfacecolor': 'black', 'markeredgecolor': 'black',
                'markersize': 4.5,
            },
            whiskerprops={'color': '#9db6bd', 'linewidth': 1.1},
            capprops={'color': '#9db6bd', 'linewidth': 1.1},
        )
        for patch in box['boxes']:
            patch.set_facecolor('#d7e4e7')
            patch.set_edgecolor('#9db6bd')
        ax.set_xlim(-0.6, 15.6)
        ax.tick_params(axis='y', labelsize=20)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        return box

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_boxplot(ax, attn_values[0])
    paths.extend(ctx.emit(fig, f'l1meanattn_head0-{ctx.subject}.svg'))

    fig, ax = plt.subplots(figsize=(8, 5))
    draw_boxplot(ax, attn_values[1])
    ax2 = ax.twinx()
    value_x = np.arange(6, 15)
    box_means = attn_mean[1, sort_by_value]
    target_min = box_means[6]
    target_mean = box_means[6:15].mean()
    value_min = min(actual_value)
    value_mean = np.mean(actual_value)
    if value_mean == value_min:
        raise ValueError('Cannot align value curve: its mean equals its minimum.')
    value_scale = (target_mean - target_min) / (value_mean - value_min)
    if value_scale == 0:
        raise ValueError('Cannot align value curve: the requested boxplot targets have identical means.')
    ax2.plot(value_x, actual_value, color='#d95f02', lw=3, alpha=0.75, zorder=4)
    left_min, left_max = ax.get_ylim()
    ax2.set_ylim(
        value_min + (left_min - target_min) / value_scale,
        value_min + (left_max - target_min) / value_scale,
    )
    ax2.tick_params(axis='y', labelcolor='#d95f02', color='#d95f02', labelsize=20)
    ax2.spines['right'].set_color('#d95f02')
    ax2.spines['top'].set_visible(False)
    paths.extend(ctx.emit(fig, f'l1meanattn_head1-{ctx.subject}.svg'))
    return paths


def _linearized_l1_terms(ctx):
    model_ln = _require_ln(ctx)
    s_ = ctx.sample0[6]
    X = s_[100:101, ...]
    b_attn = attn_baseline(model_ln, X)
    f_attn = feat_attn(model_ln, X)
    walls_state = deformat(s_[0].clone())
    walls_state[..., 1:17] = 0
    walls_state[..., 18:] = 0
    ker_feat = np.array(attn_ker_feat_linearizedLN(model_ln))
    ker_reshape = turn_ker_into_patches(ker_feat, ctx.configs)
    return s_, X, b_attn, f_attn, walls_state, ker_reshape


def plot_cell15_maze_comp(ctx):
    _, _, b_attn, _, walls_state, _ = _linearized_l1_terms(ctx)
    x, y = np.meshgrid(range(28), range(32))
    y0, x0 = np.where(walls_state[:, :, 0] == 1)
    paths = []
    for h in range(2):
        fig, ax = plt.subplots(figsize=(10, 16))
        fig.subplots_adjust(right=0.84)
        ax.set_aspect('equal', adjustable='box')
        z = attn_reshape(b_attn[h], ctx.configs)[2:34, :]
        image = ax.scatter(x.ravel(), y.ravel(), marker='s', s=352, c=z.ravel(), cmap='coolwarm')
        ax.invert_yaxis()
        plt.scatter(x0, y0, marker='s', s=352, facecolors=[0, 0, 0, 0], edgecolors=[.1, .1, .2, 1], linewidths=2)
        cax = inset_axes(
            ax, width='3%', height='16.67%', loc='lower left', borderpad=0,
            bbox_to_anchor=(1.04, 0, 1, 1), bbox_transform=ax.transAxes,
        )
        colorbar = fig.colorbar(image, cax=cax, orientation='vertical')
        colorbar.set_ticks([np.nanmin(z), np.nanmax(z)])
        colorbar.set_ticklabels([f'{np.nanmin(z):.3g}', f'{np.nanmax(z):.3g}'])
        paths.extend(ctx.emit(fig, f'l1mazecomp_heatmap_head{h}-{ctx.subject}.svg'))
    return paths


def plot_cell16_l1_components(ctx):
    _, _, b_attn, _, walls_state, ker_reshape = _linearized_l1_terms(ctx)
    paths = []
    for h in range(2):
        overlay_attn_on_seq(walls_state, attn_reshape(b_attn[h], ctx.configs)[2:34, :], hold_on=True)
        fig = plt.gcf()
        paths.extend(ctx.emit(fig, f'l1mazecomp_head{h}-{ctx.subject}.svg'))
    ker_r2 = einops.rearrange(ker_reshape, 'frame feat head (ker0 ker1)->head (frame feat) ker0 ker1', ker0=2)
    ker4plot = einops.rearrange(ker_r2, 'head (frame feat) ker0 ker1 -> head (frame ker0) (feat ker1)', feat=16)
    for h in range(ker4plot.shape[0]):
        fig = plt.figure(figsize=(17, 2))
        ax = sns.heatmap(ker4plot[h, ...])
        cbar = ax.collections[0].colorbar
        cbar.ax.tick_params(labelsize=20)
        paths.extend(ctx.emit(fig, f'l1attnW_head{h}-{ctx.subject}.svg'))
    return paths


def plot_cell17_l1_weight_by_value(ctx):
    _, _, _, _, _, ker_reshape = _linearized_l1_terms(ctx)
    sort_by_value = np.array([17, 9, 10, 13, 14, 12, 16, 2, 5, 3, 8, 11, 15, 7, 4, 6]) - 2
    actual_value = [2, 3, 4, 5, 8, 8, 8, 12, 17]
    paths = []
    for h in range(2):
        line_color = '#007ca8'
        frame_minus_two_color = '#72b4cd'
        frame_minus_one_color = '#007db7'
        value_color = '#5b987a'
        fig = plt.figure(figsize=[7, 5])
        ax = fig.gca()
        mean_weight = ker_reshape.mean(0).mean(-1)[:, h][sort_by_value]
        frame_minus_two = einops.rearrange(
            ker_reshape[0, [sort_by_value[:]], h, :].squeeze(),
            'feat tile->(feat tile)', feat=16, tile=4,
        )
        frame_minus_one = einops.rearrange(
            ker_reshape[1, [sort_by_value[:]], h, :].squeeze(),
            'feat tile->(feat tile)', feat=16, tile=4,
        )
        ax.plot(mean_weight, color=line_color, linewidth=2.2, zorder=3)
        ax.scatter(np.repeat(np.arange(16), 4), frame_minus_two,
                    marker='D', facecolors='none', edgecolors=frame_minus_two_color,
                    linewidths=1.3, s=15, alpha=0.85, label='t=-2', zorder=4)
        ax.scatter(np.repeat(np.arange(16), 4), frame_minus_one,
                    marker='D', facecolors='none', edgecolors=frame_minus_one_color,
                    linewidths=1.3, s=15, alpha=0.9, label='t=-1', zorder=4)
        ax.set_xticks(np.arange(16))
        ax.tick_params(axis='x', labelbottom=False, colors='0.35', length=3, width=1.1, direction='out')
        ax.tick_params(axis='y', labelsize=20, colors=line_color, length=4, width=1.4, direction='out')
        ax.set_ylabel('Attention Weights', color=line_color, fontsize=20)
        ax.axhline(y=0, linestyle=':', color='0.55', linewidth=1.4, zorder=2)
        y_min = min(0, np.min(mean_weight), np.min(frame_minus_two), np.min(frame_minus_one))
        y_max = max(0, np.max(mean_weight), np.max(frame_minus_two), np.max(frame_minus_one))
        y_padding = max((y_max - y_min) * 0.04, 0.5)
        # Match the zero position of the secondary axis, whose range is [-12, 18].
        y_lower = min(y_min - y_padding, -(y_max + y_padding) / 1.5)
        ax.set_ylim(y_lower, -1.5 * y_lower)

        # Keep the reward bars behind the data, without exporting a second bottom axis.
        bar_ax = ax.twinx()
        bar_ax.set_zorder(ax.get_zorder() - 1)
        ax.patch.set_visible(False)
        bar_ax.patch.set_visible(False)
        bar_ax.bar(np.arange(7, 16), actual_value, linewidth=0, alpha=0.95, color=value_color, zorder=0)
        bar_ax.set_ylim([-12, 18])
        bar_ax.xaxis.set_visible(False)
        bar_ax.yaxis.set_visible(False)
        for spine in bar_ax.spines.values():
            spine.set_visible(False)

        # A separate transparent axis keeps the colored right spine above every data layer.
        right_ax = ax.twinx()
        right_ax.set_zorder(ax.get_zorder() + 1)
        right_ax.patch.set_visible(False)
        right_ax.set_ylim([-12, 18])
        right_ax.tick_params(axis='y', labelcolor=value_color, color=value_color, labelsize=20,
                             length=4, width=1.4, direction='out')
        right_ax.set_ylabel('Reward Size', color=value_color, fontsize=20)
        right_ax.xaxis.set_visible(False)
        right_ax.spines['left'].set_visible(False)
        right_ax.spines['bottom'].set_visible(False)
        right_ax.spines['top'].set_visible(False)
        right_ax.spines['right'].set_color(value_color)
        right_ax.spines['right'].set_linewidth(1.6)
        ax.spines['left'].set_color(line_color)
        ax.spines['left'].set_linewidth(1.6)
        ax.spines['bottom'].set_color('0.45')
        ax.spines['bottom'].set_linewidth(1.2)
        for axis in (ax.xaxis, ax.yaxis, right_ax.yaxis):
            axis.set_zorder(10)
        for spine in (*ax.spines.values(), *right_ax.spines.values()):
            spine.set_zorder(10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        paths.extend(ctx.emit(fig, f'l1attnW_ftmodel_head{h}-{ctx.subject}.svg'))
    return paths


def plot_cell18_manipulation(ctx):
    mcorrs = [np.concatenate(x) for x in ctx.results['manip_corrs']]
    mean_corr = np.array([x.mean(0) for x in mcorrs])
    sem_corr = np.array([x.std(0) / np.sqrt(x.shape[0] - 1) for x in mcorrs])
    head1_color = '#315a97'
    head2_color = '#b55645'
    err_color = '#2f2f38'
    paths = []
    fig = plt.figure(figsize=[9, 7])
    plt.bar(np.arange(4) - 0.2, mean_corr[:4, 0], width=0.4, color=head1_color, label='head 1')
    plt.errorbar(
        np.arange(4) - 0.2, mean_corr[:4, 0], sem_corr[:4, 0],
        linestyle='', color=err_color, mew=100, linewidth=10
    )
    plt.bar(np.arange(4) + 0.2, mean_corr[:4, 1], width=0.4, color=head2_color, label='head 2')
    plt.errorbar(
        np.arange(4) + 0.2, mean_corr[:4, 1], sem_corr[:4, 1],
        linestyle='', color=err_color, mew=100, linewidth=10
    )
    _axis_ticks(fig, 30, 30)
    plt.legend(fontsize=25, loc='center left', bbox_to_anchor=(1.05, 0.5))
    paths.extend(ctx.emit(fig, f'manipulation_head1-{ctx.subject}.svg'))

    fig = plt.figure(figsize=[10, 7])
    ax = fig.add_subplot(111)
    condition_labels = ['maze', 'empty', 'random pac']
    head_positions = np.repeat(np.arange(3, dtype=float), 2) + np.tile([-0.22, 0.22], 3)
    violin_data = [mcorrs[condition][:, head] for condition in range(3) for head in range(2)]
    _half_violin_boxplot(
        ax, violin_data, [''] * len(violin_data), [head1_color, head2_color] * 4,
        width=0.40, positions=head_positions
    )
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(condition_labels)
    ax.tick_params(axis='x', labelsize=16)
    ax.tick_params(axis='y', labelsize=30)
    ax.set_ylim(-1, 1)
    ax.legend(
        handles=[
            Patch(facecolor=head1_color, edgecolor='0.1', label='head 1'),
            Patch(facecolor=head2_color, edgecolor='0.1', label='head 2'),
        ],
        frameon=False, fontsize=20, loc='upper left', bbox_to_anchor=(1.02, 1.0)
    )
    fig.subplots_adjust(right=0.78)
    paths.extend(ctx.emit(fig, f'manipulation_head1_violin-{ctx.subject}.svg'))
    return paths


def plot_cell19_patch_vs_object(ctx):
    _, p_attn_ori, p_attn_samples, o_attn_samples, _, _, n_overlap = ctx.objattn('train')
    dotnum = 100
    paths = []
    for head in range(2):
        selind = np.concatenate((range(30), range(90, 91)))
        x = np.concatenate(o_attn_samples, axis=0)[:, head, :, :][:, :, selind]
        y = np.concatenate(p_attn_samples, axis=0)[:, head]
        n_ovlp = np.concatenate(n_overlap)
        clr = ['#c1372d', '#70b36a', '#f58249', '#3f63ac', '#e6b340', '#94519c', '#202020']
        clrl = ['#b1271d', '#60a35a', '#e57239', '#2f539c', '#d6a330', '#84418c', '#101010']
        fig = plt.figure(figsize=[6, 6])
        plt.axvline(x=0, linestyle=':', color=[.5, .5, .5], linewidth=4)
        plt.axhline(y=0, linestyle=':', color=[.5, .5, .5], linewidth=4)
        for i in range(5, -1, -1):
            idx = n_ovlp == i
            xv = (x[:, :, :-1].sum(1).sum(1) + x[:, :, -1].mean(1))[idx]
            yv = y[idx]
            plt.scatter(xv[:dotnum], yv[:dotnum], s=44, alpha=0.7, color=clr[i], label=i)
            data = np.array([xv, yv]).T
            mean_estimated = data.mean(0)
            cov_estimated = np.cov(data, rowvar=False)
            contour_ax = plot_gaussian_contour(mean_estimated, cov_estimated, n_sigma=1.5, color=clrl[i])
            contour_ax.lines[-1].set_linewidth(3.2)
            eigenvalues, eigenvectors = np.linalg.eigh(cov_estimated)
            major_axis_vector = eigenvectors[:, np.argmax(eigenvalues)]
            major_axis_length = 3.6 * np.sqrt(eigenvalues[np.argmax(eigenvalues)])
            endp = mean_estimated + major_axis_vector * major_axis_length
            startp = mean_estimated - major_axis_vector * major_axis_length
            plt.plot([startp[0], endp[0]], [startp[1], endp[1]], color=clr[i], linewidth=3.5, linestyle='--')
        _axis_ticks(fig, 28, 28)
        ax = fig.axes[0]
        ax.grid(False)
        x_data_min, x_data_max = ax.dataLim.intervalx
        y_data_min, y_data_max = ax.dataLim.intervaly
        if not np.all(np.isfinite([x_data_min, x_data_max, y_data_min, y_data_max])):
            raise ValueError('Cannot determine equal-scale limits from non-finite plot data')
        axes_box = ax.get_position()
        axes_aspect = (axes_box.height * fig.get_figheight()) / (axes_box.width * fig.get_figwidth())
        if axes_aspect <= 0:
            raise ValueError('Axes physical aspect ratio must be positive')

        # Use a symmetric y range and expand x to retain equal data-unit scale.
        x_data_span = x_data_max - x_data_min
        y_half_required = max(abs(y_data_min), abs(y_data_max))
        if x_data_span <= 0 or y_half_required <= 0:
            raise ValueError('Plot data must span both x and y to define equal-scale limits')
        x_span_required = max(x_data_span, 2 * y_half_required / axes_aspect) * 1.05
        y_tick_step = 5 * int(np.ceil((x_span_required * axes_aspect / 2) / 5))
        y_span = 2 * y_tick_step
        x_span = y_span / axes_aspect
        x_center = (x_data_min + x_data_max) / 2
        ax.set_xlim(x_center - x_span / 2, x_center + x_span / 2)
        y_ticks = np.array([-y_tick_step, 0, y_tick_step])
        ax.set_ylim(-y_tick_step, y_tick_step)
        ax.set_yticks(y_ticks)
        ax.set_aspect('equal', adjustable='box')
        ax.tick_params(
            axis='both', which='major', bottom=True, top=False, left=True, right=False,
            length=6, width=1.5, direction='out'
        )
        plt.legend(fontsize=16)
        paths.extend(ctx.emit(fig, f'pattn_vs_oattn_head{head}-{ctx.subject}.svg'))
    return paths


def _recover_feature_specific_weight_factors(latentmaps, latent_maps):
    """Recover explicit a, b, w factors using symmetric square-root SVD scaling."""
    recon_sharemapWM, W_feat, B_feat = latentmaps
    records = []
    slope_rows = []
    intercept_rows = []
    slope_weights = []
    intercept_weights = []

    for h in range(2):
        for j in range(len(W_feat)):
            n_dir = np.asarray(W_feat[j]).shape[1]
            for d in range(n_dir):
                latent_map = np.asarray(latent_maps[j])[h, d].squeeze()
                map_w = np.asarray(W_feat[j])[h, d].squeeze()
                map_b = np.asarray(B_feat[j])[h, d].squeeze()
                if latent_map.ndim != 1 or map_w.ndim != 1 or map_b.ndim != 1:
                    raise ValueError(
                        f'Unexpected factor-recovery shapes for J{j} D{d} H{h}: '
                        f'{latent_map.shape}, {map_w.shape}, {map_b.shape}'
                    )
                if map_w.shape != map_b.shape:
                    raise ValueError(f'Mismatched map_w/map_b shapes for J{j} D{d} H{h}')
                records.append((j, d, h))
                slope_rows.append(map_w)
                intercept_rows.append(map_b)
                slope_weights.append(np.linalg.norm(latent_map))
                intercept_weights.append(np.sqrt(latent_map.size))

    slope_rows = np.asarray(slope_rows)
    intercept_rows = np.asarray(intercept_rows)
    slope_weights = np.asarray(slope_weights)
    intercept_weights = np.asarray(intercept_weights)
    if np.any(slope_weights == 0):
        raise ValueError('Cannot recover feature-specific factors from a zero-norm shared map')

    weighted_rows = np.vstack([
        slope_rows * slope_weights[:, None],
        intercept_rows * intercept_weights[:, None],
    ])
    _, singular_values, vh = np.linalg.svd(weighted_rows, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] == 0:
        raise ValueError('Cannot recover feature-specific factors from a rank-zero coefficient matrix')

    shared_weight = vh[0] * np.sqrt(singular_values[0])
    if np.nansum(shared_weight) < 0:
        shared_weight = -shared_weight
    denominator = np.dot(shared_weight, shared_weight)
    row_coefficients = weighted_rows @ shared_weight / denominator
    n_units = len(records)
    a_values = row_coefficients[:n_units] / slope_weights
    b_values = row_coefficients[n_units:] / intercept_weights
    factors = {
        record: (float(a_values[idx]), float(b_values[idx]))
        for idx, record in enumerate(records)
    }
    n_positions = int(np.asarray(recon_sharemapWM[0]).shape[2])
    return np.asarray(shared_weight), factors, n_positions


def plot_cell20_feature_specific_weight(ctx, latentmaps, latent_maps, solver_name='feature_specific_weight'):
    """Compare observed and explicitly reconstructed feature maps for one map unit."""
    recon_sharemapWM, W_feat, B_feat = latentmaps
    attnWM_nospatial_mean = ctx.weightmaps['attnWM_nospatial_mean']
    walkable = ctx.walkable
    j, d, h = 19, 2, 0
    feature_indices = [1, 2, 5, 8, 10, 11]
    shared_weight, factors, n_positions = _recover_feature_specific_weight_factors(latentmaps, latent_maps)
    a_value, b_value = factors[(j, d, h)]
    latent_map = np.asarray(latent_maps[j])[h, d].squeeze()
    if latent_map.ndim != 1:
        raise ValueError(f'Expected a one-dimensional shared map for J{j} D{d} H{h}; got {latent_map.shape}')

    map_pairs = []
    for f in feature_indices:
        true_map = np.asarray(attnWM_nospatial_mean[j])[d, h, :, f].squeeze()
        reconstructed_map = (a_value * latent_map + b_value) * shared_weight[f]
        cached_map = np.asarray(recon_sharemapWM[j])[d, h, :, f].squeeze()
        if not np.allclose(reconstructed_map, cached_map, rtol=1e-6, atol=2e-7):
            max_error = float(np.max(np.abs(reconstructed_map - cached_map)))
            raise ValueError(
                f'Recovered a/b/w factors do not reproduce the cached map for J{j} D{d} H{h} F{f}: '
                f'maximum absolute error {max_error:.3e}'
            )
        map_pairs.append((f, true_map, reconstructed_map))

    shared_vmin = min(float(np.nanmin(map)) for _, true_map, reconstructed_map in map_pairs for map in (true_map, reconstructed_map))
    shared_vmax = max(float(np.nanmax(map)) for _, true_map, reconstructed_map in map_pairs for map in (true_map, reconstructed_map))
    paths = []
    json_features = []
    for f, true_map, reconstructed_map in map_pairs:
        fig, axes = plt.subplots(1, 2, figsize=(10, 6))
        sns.heatmap(
            walkable2map(true_map, walkable, fill=np.nan),
            ax=axes[0], cbar=False, vmin=shared_vmin, vmax=shared_vmax,
        )
        sns.heatmap(
            walkable2map(reconstructed_map, walkable, fill=np.nan),
            ax=axes[1], cbar=False, vmin=shared_vmin, vmax=shared_vmax,
        )
        axes[0].set_title('Transformer feature map')
        axes[1].set_title('Feature-specific reconstruction')
        fig.suptitle(f'J{j:02} D{d} H{h} F{f:02}')
        fig.tight_layout()
        paths.extend(
            ctx.emit(fig, f'exampleweightmap_compare_J{j:02}D{d}H{h}F{f:02}-{ctx.subject}_{solver_name}.svg')
        )
        json_features.append({
            'feature_index': f,
            'w': float(shared_weight[f]),
            'map_w': float(np.asarray(W_feat[j])[h, d, f]),
            'map_b': float(np.asarray(B_feat[j])[h, d, f]),
        })

    payload = {
        'solver': solver_name,
        'u': {'junction': j, 'direction': d, 'head': h},
        'n_positions': n_positions,
        'factorization': {
            'method': 'weighted_rank1_svd',
            'sign_convention': 'sum(w) >= 0',
            'scale_convention': 'sqrt(sigma_1) is split equally between w and (a, b)',
        },
        'color_range': {'vmin': shared_vmin, 'vmax': shared_vmax},
        'a': a_value,
        'b': b_value,
        'features': json_features,
    }
    fig = plt.figure(figsize=(5, 6))
    sns.heatmap(walkable2map(latent_map, walkable, fill=np.nan), cbar=False)
    plt.title(f'J{j:02} D{d} H{h} shared latent map')
    paths.extend(
        ctx.emit(fig, f'exampleweightmap_latentmap_J{j:02}D{d}H{h}-{ctx.subject}_{solver_name}.svg')
    )
    paths.extend(
        ctx.emit_json(
            _to_jsonable(payload),
            f'exampleweightmap_parameters_J{j:02}D{d}H{h}-{ctx.subject}_{solver_name}.json',
        )
    )
    return paths




def _map_corr_norm(ctx):
    attnWM_nospatial_mean = ctx.weightmaps['attnWM_nospatial_mean']
    AttnMazeComp = ctx.weightmaps['AttnMazeComp']
    walkable = ctx.walkable
    corr = [[], []]
    norm = [[], []]
    for h in range(2):
        for j in tqdm(range(34)):
            for d in range(attnWM_nospatial_mean[j].shape[0]):
                corr[h].append(np.corrcoef(np.concatenate((
                    attnWM_nospatial_mean[j][d, h, ...].T,
                    attn_reshape(AttnMazeComp[j][d, h], ctx.configs)[2:34][walkable == 1].reshape(1, -1)
                ))))
                norm[h].append(np.linalg.norm(attnWM_nospatial_mean[j][d, h, ...], axis=0))
    return np.array(corr), np.array(norm)


def plot_cell21_map_corr(ctx):
    corr, norm = _map_corr_norm(ctx)
    paths = []
    for h in range(2):
        corr_mean = corr[h].mean(0)[:-1, :-1]
        similarity_matrix = corr_mean.copy()
        np.fill_diagonal(similarity_matrix, np.nan)
        mean_similarity = np.nanmean(similarity_matrix, axis=0)
        mean_contribution = norm[h].mean(0)
        red = '#c43e3c'
        green = '#4e9671'

        fig = plt.figure(figsize=(9, 12.5))
        grid = fig.add_gridspec(
            2, 2, height_ratios=[3, 1], width_ratios=[30, 1.2],
            hspace=0.16, wspace=0.12
        )
        heat_ax = fig.add_subplot(grid[0, 0])
        colorbar_ax = fig.add_subplot(grid[0, 1])
        curve_ax = fig.add_subplot(grid[1, 0])
        sns.heatmap(
            corr_mean, vmin=-1, vmax=1, cmap='coolwarm', linewidths=0, square=True,
            ax=heat_ax, cbar_ax=colorbar_ax
        )
        heat_ax.grid(False)

        heat_x = np.arange(corr_mean.shape[1]) + 0.5
        contribution_x = np.arange(mean_contribution.shape[0]) + 0.5
        curve_ax.plot(heat_x, mean_similarity, color=red, linewidth=5)
        curve_ax.set_xlim(heat_ax.get_xlim())
        curve_ax.set_ylabel('Mean similarity', color=red, fontsize=20)
        curve_ax.set_ylim(-0.25, 0.55)
        curve_ax.set_yticks([-0.2, 0.5])
        curve_ax.tick_params(axis='y', labelcolor=red, color=red, width=4)
        curve_ax.spines['left'].set_color(red)
        curve_ax.spines['left'].set_linewidth(4)
        curve_ax.spines['top'].set_visible(False)
        curve_ax.grid(False)

        contribution_ax = curve_ax.twinx()
        curve_ax.set_zorder(2)
        contribution_ax.set_zorder(3)
        curve_ax.patch.set_visible(False)
        contribution_ax.patch.set_visible(False)
        contribution_ax.plot(contribution_x, mean_contribution, color=green, linewidth=5)
        contribution_ax.set_ylabel('Mean contribution', color=green, fontsize=20)
        similarity_min = np.nanmin(mean_similarity)
        similarity_max = np.nanmax(mean_similarity)
        contribution_min = np.nanmin(mean_contribution)
        contribution_max = np.nanmax(mean_contribution)
        similarity_span = similarity_max - similarity_min
        if similarity_span <= 0 or contribution_max <= contribution_min:
            raise ValueError('Mean similarity and mean contribution must each have non-zero range')
        similarity_position_min = (similarity_min + 0.25) / 0.75
        similarity_position_max = (similarity_max + 0.25) / 0.75
        contribution_span = (contribution_max - contribution_min) / (
            similarity_position_max - similarity_position_min
        )
        contribution_ylim_min = contribution_min - similarity_position_min * contribution_span
        contribution_ylim_max = contribution_ylim_min + contribution_span
        contribution_ax.set_ylim(contribution_ylim_min, contribution_ylim_max)
        contribution_tick_min = int(np.ceil(contribution_ylim_min / 10) * 10)
        contribution_tick_max = int(np.floor(contribution_ylim_max / 10) * 10)
        if contribution_tick_min > contribution_tick_max:
            raise ValueError('Contribution range contains no multiple-of-ten tick')
        contribution_ax.set_yticks(np.unique([contribution_tick_min, contribution_tick_max]))
        contribution_ax.tick_params(axis='y', labelcolor=green, color=green, width=4)
        contribution_ax.spines['right'].set_color(green)
        contribution_ax.spines['right'].set_linewidth(4)
        contribution_ax.spines['bottom'].set_linewidth(4)
        contribution_ax.spines['top'].set_visible(False)
        curve_ax.set_xlabel('Feature index', fontsize=18)
        for axis in (curve_ax.xaxis, curve_ax.yaxis, contribution_ax.yaxis):
            axis.set_zorder(10)
        for spine in (curve_ax.spines['left'], curve_ax.spines['bottom'], contribution_ax.spines['right']):
            spine.set_zorder(10)
        paths.extend(ctx.emit(fig, f'mapcorr_head{h}-{ctx.subject}.svg'))
    return paths


def _global_nonempty_rank_limit(distance_by_session, label):
    if len(distance_by_session) == 0:
        raise ValueError(f'No sessions are available for {label}')

    n_samples = 0
    max_rank = 0
    vectors_by_session = []
    for i_session, session_distances in enumerate(distance_by_session):
        vectors = [np.asarray(vector, dtype=float).ravel() for vector in session_distances]
        session_max_rank = max((vector.shape[0] for vector in vectors), default=0)
        if session_max_rank == 0:
            raise ValueError(f'No nonempty-object ranks are available for {label} session {i_session}')
        vectors_by_session.append(vectors)
        n_samples += len(vectors)
        max_rank = max(max_rank, session_max_rank)

    support = np.zeros(max_rank, dtype=int)
    for i_session, vectors in enumerate(vectors_by_session):
        for i_vector, vector in enumerate(vectors):
            if not np.all(np.isfinite(vector)):
                raise ValueError(f'Non-finite distance values in {label} session {i_session}, sample {i_vector}')
            support[:vector.shape[0]] += 1
    valid_rank = support > n_samples * 0.1
    if not np.any(valid_rank):
        raise ValueError(f'No rank has sufficient sample support for {label}')
    return np.where(valid_rank)[0][-1] + 1


def _sessionwise_nonempty_rank_curves(distance_by_session, label, n_rank):
    if n_rank < 1:
        raise ValueError(f'n_rank must be positive for {label}, got {n_rank}')
    curves = []
    for i_session, session_distances in enumerate(distance_by_session):
        vectors = [np.asarray(vector, dtype=float).ravel() for vector in session_distances]
        if len(vectors) == 0:
            raise ValueError(f'No samples are available for {label} session {i_session}')
        matrix = np.full((len(vectors), n_rank), np.nan)
        for i_vector, vector in enumerate(vectors):
            if not np.all(np.isfinite(vector)):
                raise ValueError(f'Non-finite distance values in {label} session {i_session}, sample {i_vector}')
            n_vector_rank = min(vector.shape[0], n_rank)
            matrix[i_vector, :n_vector_rank] = np.flip(vector)[:n_vector_rank]
        counts = np.isfinite(matrix).sum(axis=0)
        curve = np.full(n_rank, np.nan)
        valid = counts > 0
        curve[valid] = np.nansum(matrix[:, valid], axis=0) / counts[valid]
        curves.append(curve)

    return np.asarray(curves)


def _sessionwise_rank_curve_statistics(model_curves, shuffle_curves, label):
    model_curves = np.asarray(model_curves, dtype=float)
    shuffle_curves = np.asarray(shuffle_curves, dtype=float)
    if model_curves.shape != shuffle_curves.shape:
        raise ValueError(
            f'Model and shuffle session-curve shapes differ for {label}: '
            f'{model_curves.shape} vs {shuffle_curves.shape}'
        )

    model_correlations = []
    shuffle_correlations = []
    for i_session, (model_curve, shuffle_curve) in enumerate(zip(model_curves, shuffle_curves)):
        valid = np.isfinite(model_curve) & np.isfinite(shuffle_curve)
        if valid.sum() < 2:
            raise ValueError(
                f'Fewer than two globally supported ranks are available for {label} session {i_session}'
            )
        rank = np.arange(valid.sum())
        model_correlations.append(stats.spearmanr(rank, model_curve[valid]).statistic)
        shuffle_correlations.append(stats.spearmanr(rank, shuffle_curve[valid]).statistic)

    model_correlations = np.asarray(model_correlations, dtype=float)
    shuffle_correlations = np.asarray(shuffle_correlations, dtype=float)
    if not np.all(np.isfinite(model_correlations)) or not np.all(np.isfinite(shuffle_correlations)):
        raise ValueError(f'Non-finite sessionwise Spearman correlation for {label}')
    test = stats.wilcoxon(model_correlations, shuffle_correlations, alternative='two-sided')
    n_sessions = model_correlations.shape[0]
    model_std = np.std(model_correlations, ddof=1) if n_sessions > 1 else 0.0
    shuffle_std = np.std(shuffle_correlations, ddof=1) if n_sessions > 1 else 0.0
    return {
        'label': label,
        'n_sessions': int(n_sessions),
        'n_ranks': int(model_curves.shape[1]),
        'rank_order': 'high_to_low_attention',
        'mean': float(model_correlations.mean()),
        'sem': float(model_std / np.sqrt(n_sessions)),
        'std': float(model_std),
        'shuffle_mean': float(shuffle_correlations.mean()),
        'shuffle_sem': float(shuffle_std / np.sqrt(n_sessions)),
        'shuffle_std': float(shuffle_std),
        'paired_difference_mean': float((model_correlations - shuffle_correlations).mean()),
        'test_name': 'Wilcoxon signed-rank test, two-sided, paired sessionwise Spearman correlations',
        'test_statistic': float(test.statistic),
        'p_value': float(test.pvalue),
        'model_correlations': model_correlations,
        'shuffle_correlations': shuffle_correlations,
    }


def _validate_paired_nonempty_distances(distance_by_session, shuffle_by_session, label):
    if len(distance_by_session) != len(shuffle_by_session):
        raise ValueError(
            f'Model and shuffle session counts differ for {label}: '
            f'{len(distance_by_session)} vs {len(shuffle_by_session)}'
        )
    for i_session, (session_distances, session_shuffle) in enumerate(
        zip(distance_by_session, shuffle_by_session)
    ):
        if len(session_distances) != len(session_shuffle):
            raise ValueError(
                f'Model and shuffle sample counts differ for {label} session {i_session}: '
                f'{len(session_distances)} vs {len(session_shuffle)}'
            )
        for i_sample, (distance, shuffle) in enumerate(zip(session_distances, session_shuffle)):
            if np.asarray(distance).shape != np.asarray(shuffle).shape:
                raise ValueError(
                    f'Model and shuffle rank shapes differ for {label} session {i_session}, '
                    f'sample {i_sample}: {np.asarray(distance).shape} vs {np.asarray(shuffle).shape}'
                )


def _plot_condensed_recon(ctx, cache_name, suffix=''):
    recon_payload = ctx.figure_cache(cache_name)
    if not isinstance(recon_payload, dict):
        raise ValueError(
            f'{cache_name} uses the legacy condensed-model cache format. '
            'Run analyze_condensed_model(..., mode="recompute") to generate sessionwise shuffle data.'
        )
    required_keys = {'distance_by_session', 'shuffle_distance_by_session'}
    missing_keys = required_keys.difference(recon_payload)
    if missing_keys:
        raise ValueError(
            f'{cache_name} is missing condensed-model cache fields: {sorted(missing_keys)}. '
            'Run analyze_condensed_model(..., mode="recompute") to regenerate it.'
        )
    d_rolloutrecon_smo = recon_payload['distance_by_session']
    d_shuf_rolloutrecon_smo = recon_payload['shuffle_distance_by_session']
    if len(d_rolloutrecon_smo) != len(d_shuf_rolloutrecon_smo):
        raise ValueError(
            f'Model and shuffle reconstruction groups differ for {cache_name}: '
            f'{len(d_rolloutrecon_smo)} vs {len(d_shuf_rolloutrecon_smo)}'
        )
    paths = []
    for im, (d_roll, d_shuf) in enumerate(zip(d_rolloutrecon_smo, d_shuf_rolloutrecon_smo)):
        _validate_paired_nonempty_distances(d_roll, d_shuf, f'{cache_name}_group{im}')
        n_obj = np.concatenate([[len(x) for x in y] for y in d_roll])
        N = np.unique(n_obj)
        dist_by_nobj = [[] for _ in range(len(N))]
        for i in d_roll:
            for j in i:
                l = len(j)
                dist_by_nobj[np.where(N == l)[0][0]].append(j)
        dist_by_nobj = [np.array(x) for x in dist_by_nobj]
        distmat = np.nan * np.zeros((np.sum([x.shape[0] for x in dist_by_nobj]), N.max()))
        i = 0
        for dbn in dist_by_nobj:
            n_sample = dbn.shape[0]
            distmat[i:i + n_sample, :dbn.shape[1]] = np.fliplr(dbn)
            i += n_sample
        p10 = len(n_obj) * 0.1
        cr = np.sum(distmat == distmat, axis=0) > p10
        n_show = np.where(cr)[0][-1]
        fig = plt.figure(figsize=(15, 12))
        sem = np.nanstd(distmat[:, :n_show], axis=0) / np.sqrt(np.nansum(distmat[:, :n_show] == distmat[:, :n_show], axis=0) - 1)
        plt.fill_between(np.arange(n_show) + 1, np.nanmean(distmat[:, :n_show] - sem, axis=0),
                         np.nanmean(distmat[:, :n_show], axis=0) + sem, alpha=0.2, color=[0., 0., 0.])
        plt.plot(np.arange(n_show) + 1, np.nanmean(distmat[:, :n_show], axis=0), alpha=0.8, color=[0., 0., 0.], lw=5)
        _axis_ticks(fig, 60, 60)
        paths.extend(ctx.emit(fig, f'condensed_model_distcurve-{ctx.subject}{suffix}.svg'))

        n_show_sessionwise = _global_nonempty_rank_limit(
            d_roll, f'{cache_name}_model_group{im}'
        )
        n_show_shuffle = _global_nonempty_rank_limit(
            d_shuf, f'{cache_name}_shuffle_group{im}'
        )
        if n_show_sessionwise != n_show_shuffle:
            raise ValueError(
                f'Model and shuffle global nonempty-rank limits differ for {cache_name} group {im}: '
                f'{n_show_sessionwise} vs {n_show_shuffle}'
            )
        session_curves = _sessionwise_nonempty_rank_curves(
            d_roll, f'{cache_name}_model_group{im}', n_show_sessionwise
        )
        session_shuffle_curves = _sessionwise_nonempty_rank_curves(
            d_shuf, f'{cache_name}_shuffle_group{im}', n_show_sessionwise
        )
        x = np.arange(n_show_sessionwise) + 1

        fig = plt.figure(figsize=(8, 7))
        ax = fig.gca()
        for curve in session_curves:
            ax.plot(x, curve[:n_show_sessionwise], alpha=0.15, color=[.53, .7, .75], lw=5)
        ax.plot(
            x, np.nanmean(session_shuffle_curves[:, :n_show_sessionwise], axis=0),
            alpha=.8, color=[.2, .2, .3], lw=10,
        )
        ax.plot(
            x, np.nanmean(session_curves[:, :n_show_sessionwise], axis=0),
            alpha=1, color=[.53, .7, .75], lw=10,
        )
        _axis_ticks(fig, 50, 50)
        ax.grid(True)
        paths.extend(ctx.emit(fig, f'condensed_model_distcurve_sessionwise-{ctx.subject}{suffix}.svg'))
        stats_payload = _sessionwise_rank_curve_statistics(
            session_curves, session_shuffle_curves, f'{cache_name}_group{im}'
        )
        paths.extend(ctx.emit_json(
            _to_jsonable(stats_payload),
            f'condensed_model_distcurve_sessionwise_stats-{ctx.subject}{suffix}.json',
        ))
    return paths






def _plot_recon_crosscorr(ctx, cache_name, suffix=''):
    crosscorr_cache = ctx.figure_cache(cache_name)
    if not isinstance(crosscorr_cache, dict) or crosscorr_cache.get('version') != 2:
        raise ValueError(
            'Condensed cross-correlation cache is not version 2 and does not contain a matched original Cat0 reference. '
            'Run analyze_condensed_model(..., mode="recompute") to regenerate it.'
        )
    crss_corr_recon = np.asarray(crosscorr_cache['reconstructed'], dtype=float)
    original_cat0_matched = np.asarray(crosscorr_cache['original_cat0_matched'], dtype=float)
    if crss_corr_recon.ndim != 2 or crss_corr_recon.shape[0] != 3:
        raise ValueError(f'Expected three reconstructed cross-correlation categories, got {crss_corr_recon.shape}')
    if original_cat0_matched.shape != (crss_corr_recon.shape[1],):
        raise ValueError(
            'Matched original Cat0 must contain one value for each reconstructed sample: '
            f'got {original_cat0_matched.shape} for {crss_corr_recon.shape[1]} reconstructed samples'
        )
    crosscorr_categories = np.vstack((crss_corr_recon, original_cat0_matched))
    crosscorr_labels = ('Cat0', 'Cat1', 'Cat2', 'Original Cat0')
    paths = []
    fig = plt.figure(figsize=(8, 12))
    plt.bar(np.arange(3), crss_corr_recon.mean(1), color=[.2, .5, .5])
    plt.bar(np.arange(1, 2), crss_corr_recon.mean(1)[1], color=[.9, .75, .75])
    plt.bar(np.arange(2, 3), crss_corr_recon.mean(1)[2], color=[.9, .65, .65])
    plt.errorbar(np.arange(3), crss_corr_recon.mean(1), crss_corr_recon.std(1) / np.sqrt(crss_corr_recon.shape[1] - 1),
                 linestyle='', color='black', linewidth=10, mec=[1, 0, 0], mew=100)
    _axis_ticks(fig, 40, 40)
    fig.axes[0].set_xticks([0, 1, 2])
    fig.axes[0].set_yticks([0, .2, .4, .6])
    paths.extend(ctx.emit(fig, f'recon_crosscorr-{ctx.subject}{suffix}.svg'))

    fig = plt.figure(figsize=(12, 6))
    ax = fig.add_subplot(111)
    _half_violin_boxplot(
        ax, [crosscorr_categories[i] for i in range(4)], crosscorr_labels,
        ['#84aeb9', '#5a5b6f', '#757589', '#84aeb9'], width=0.85
    )
    ax.tick_params(axis='x', labelsize=30)
    ax.tick_params(axis='y', labelsize=40)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_ylim([0, 1])
    ax.set_yticks([0, 0.5, 1])
    paths.extend(ctx.emit(fig, f'recon_crosscorr-violin-{ctx.subject}{suffix}.svg'))
    paths.extend(ctx.emit_json(
        _to_jsonable(_crosscorr_pairwise_stats(crosscorr_categories, crosscorr_labels)),
        f'recon_crosscorr_stats-{ctx.subject}{suffix}.json',
    ))
    return paths


def _plot_l2_reconpearsoncorr(ctx, cache_name, suffix=''):
    cache = ctx.figure_cache(cache_name)
    paths = []
    for key, tile_label in [
        ('pearson_all_tiles', 'alltiles'),
        ('pearson_nonempty_tiles', 'nonempty'),
    ]:
        corr = np.asarray(cache[key])
        for head in range(2):
            vals = corr[:, head]
            vals = vals[vals == vals]
            head_label = f'h{head + 1}'
            fig, ax = plt.subplots(figsize=(6, 12))
            counts, _, _ = ax.hist(
                vals,
                bins=np.linspace(-1, 1, 45),
                color=[.45, .66, .72],
                alpha=1,
                histtype='stepfilled',
                linewidth=0,
            )
            ax.set_xlim([-1, 1])
            y_max = int(np.ceil(counts.max() / 1000) * 1000)
            y_mid = y_max // 2
            ax.set_xticks([-1, 0, 1])
            ax.set_yticks([0, y_mid, y_max])
            ax.set_ylim(0, y_max)
            ax.ticklabel_format(axis='y', style='plain', useOffset=False)
            ax.yaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
            ax.set_xlabel(r'Corr($a^{(2)}_{model}, a^{(2)}_{recon}$)', fontsize=40, labelpad=20)
            ax.set_ylabel('Counts', fontsize=40, labelpad=20)
            ax.tick_params(
                axis='both', which='major', labelsize=34, width=1.8, length=8,
                bottom=True, top=False, left=True, right=False, direction='out',
            )
            ax.xaxis.set_ticks_position('bottom')
            ax.yaxis.set_ticks_position('left')
            ax.text(
                0.05, 0.97,
                f'Head {head + 1}',
                transform=ax.transAxes,
                ha='left',
                va='top',
                fontsize=34,
                color='0.25',
            )
            ax.set_title(f'{tile_label}, mean={np.nanmean(vals):.3f}', fontsize=34, pad=16)
            ax.grid(False)
            fig.tight_layout()
            paths.extend(ctx.emit(fig, f'l2_reconpearsoncorr_{tile_label}_{head_label}-{ctx.subject}{suffix}.svg'))
    return paths






def plot_cell24_alternative_models(ctx):
    _, _, RCCo = ctx.figure_cache('alternative_patchattnmodels_v2_corrected')
    modelorder = ALTERNATIVE_MODEL_PLOT_ORDER
    fig = plt.figure()
    plt.bar(np.arange(RCCo.shape[0]) + 1, RCCo.mean(-1).mean(-1)[modelorder], width=0.8)
    plt.errorbar(np.arange(RCCo.shape[0]) + 1, RCCo.mean(-1).mean(-1)[modelorder],
                 [x.ravel().std() / np.sqrt(2 * 442 - 1) for x in RCCo[modelorder]],
                 linestyle='', color=[0, 0, 0])
    paths = ctx.emit(fig, f'alternative_patchattn_models-{ctx.subject}.svg')
    stats_payload = _alternative_model_pairwise_stats(RCCo)
    stats_payload['subject'] = ctx.subject
    stats_payload['cache_name'] = 'alternative_patchattnmodels_v2_corrected'
    paths.extend(ctx.emit_json(
        _to_jsonable(stats_payload),
        f'alternative_patchattnmodels_pairwise_stats-{ctx.subject}.json',
    ))
    return paths


def plot_cell24_alternative_models_boxplot(ctx):
    _, _, RCCo = ctx.figure_cache('alternative_patchattnmodels_v2_corrected')
    modelorder = ALTERNATIVE_MODEL_PLOT_ORDER
    data = [np.asarray(RCCo[i_model]).ravel() for i_model in modelorder]
    fig, ax = plt.subplots()
    box = ax.boxplot(
        data, positions=np.arange(1, len(data) + 1), widths=0.7,
        patch_artist=True, showfliers=False, showmeans=True,
        boxprops={'facecolor': '#d7e4e7', 'edgecolor': '#9db6bd', 'linewidth': 1.1},
        medianprops={'color': 'black', 'linewidth': 1.5},
        meanprops={
            'marker': 'o', 'markerfacecolor': 'black', 'markeredgecolor': 'black',
            'markersize': 4.5,
        },
        whiskerprops={'color': '#9db6bd', 'linewidth': 1.1},
        capprops={'color': '#9db6bd', 'linewidth': 1.1},
    )
    for patch in box['boxes']:
        patch.set_facecolor('#d7e4e7')
        patch.set_edgecolor('#9db6bd')
    ax.set_xticks(np.arange(1, len(data) + 1))
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    return ctx.emit(fig, f'alternative_patchattn_models_boxplot-{ctx.subject}.svg')


def plot_cell25_slope_models(ctx):
    mPARs, _, _ = ctx.figure_cache('alternative_patchattnmodels_v2_corrected')
    _, _, p_attn_samples, o_attn_samples, _, _, n_overlap = ctx.objattn('train')
    model_colors = {
        'ground_truth': '#1f77b4',
        'exponential': '#ff7f0e',
        'linear': '#2ca02c',
        'independent': '#d62728',
        'constant': '#9467bd',
    }
    paths = []
    for head in range(2):
        selind = np.concatenate((range(30), range(90, 91)))
        x = np.concatenate(o_attn_samples, axis=0)[:, head, :, :][:, :, selind]
        y = np.concatenate(p_attn_samples, axis=0)[:, head]
        n_ovlp = np.concatenate(n_overlap)
        slopes = []
        for i in range(5, -1, -1):
            idx = n_ovlp == i
            data = np.array([(x[:, :, :-1].sum(1).sum(1) + x[:, :, -1].mean(1))[idx], y[idx]]).T
            cov_estimated = np.cov(data, rowvar=False)
            eigenvalues, eigenvectors = np.linalg.eigh(cov_estimated)
            major_axis_vector = eigenvectors[:, np.argmax(eigenvalues)]
            slopes.append(major_axis_vector[1] / major_axis_vector[0])
        n_ = np.arange(5, -1, -1)
        fig = plt.figure(figsize=[4, 7])
        plt.plot(n_, slopes, marker='o', markersize=16, linewidth=4, color=model_colors['ground_truth'])
        plt.plot(n_, mPARs[0][head][0] ** n_ * mPARs[0][head][1], marker='o', markersize=16, linewidth=4, color=model_colors['exponential'])
        plt.plot(n_, mPARs[1][head][1] - mPARs[1][head][0] * n_, marker='o', markersize=16, linewidth=4, color=model_colors['linear'])
        plt.plot(n_, mPARs[2][head][0][n_], marker='o', markersize=16, linewidth=4, color=model_colors['independent'])
        plt.plot(n_, mPARs[5][head] * len(n_), marker='o', markersize=16, linewidth=4, color=model_colors['constant'])
        paths.extend(ctx.emit(fig, f'slope_models_comparison-head{head}-{ctx.subject}.svg'))
    return paths


def plot_cell26_mapnorm(ctx):
    corr, norm = _map_corr_norm(ctx)
    paths = []
    for h in range(2):
        fig = plt.figure(figsize=[5, 5])
        plt.scatter(corr[h, :, :-1, :-1].mean(-1).ravel(), norm[h, :, :].ravel(), s=28, alpha=0.07, marker='o', color=[0, 0, 0])
        paths.extend(ctx.emit(fig, f'mapnorm_vs_mapcorr_scatter_head{h}-{ctx.subject}.svg'))

    attnWM_nospatial_mean = ctx.weightmaps['attnWM_nospatial_mean']
    corr_combined = []
    for j in tqdm(range(34)):
        for d in range(attnWM_nospatial_mean[j].shape[0]):
            corr_combined.append(np.corrcoef(np.concatenate((attnWM_nospatial_mean[j][d, 0, ...],
                                                            attnWM_nospatial_mean[j][d, 1, ...]), axis=1).T))
    fig = plt.figure(figsize=[8, 6])
    sns.heatmap(np.array(corr_combined).mean(0), vmin=-1, vmax=1, cmap='coolwarm')
    paths.extend(ctx.emit(fig, f'cell26_mapcorr_combined-{ctx.subject}.svg'))
    return paths


def _plot_scaling_factor(ctx, latentmaps, suffix='', shared_across_heads=False):
    recon_sharemapWM, W_feat, B_feat = latentmaps
    Wcat = np.concatenate(W_feat, axis=1).squeeze()
    sort_by_value = np.array([9, 10, 13, 14, 12, 16, 2, 5, 3, 8, 11, 15, 7, 4, 6]) - 2
    actual_value = [2, 3, 4, 5, 8, 8, 8, 12, 17]
    paths = []
    if shared_across_heads:
        Bcat = np.concatenate(B_feat, axis=1).squeeze()
        n_positions = recon_sharemapWM[0].shape[2]
        weighted_rows = np.vstack([
            Wcat.reshape(-1, Wcat.shape[-1]),
            Bcat.reshape(-1, Bcat.shape[-1]) * np.sqrt(n_positions),
        ])
        _, singular_values, vh = np.linalg.svd(weighted_rows, full_matrices=False)
        if singular_values.size == 0 or singular_values[0] == 0:
            raise ValueError('Cannot plot a shared feature scale from a rank-zero coefficient matrix')
        shared_weight = vh[0] * np.sqrt(singular_values[0])
        if np.nansum(shared_weight) < 0:
            shared_weight = -shared_weight
    for h in range(2):
        fig = plt.figure(figsize=[10, 4])
        feature_weight = shared_weight if shared_across_heads else np.abs(Wcat[h, :, :]).mean(0)
        plt.plot(np.abs(feature_weight)[sort_by_value], linewidth=5, color=[.7, .340, .340])
        plt.plot(np.abs(feature_weight)[sort_by_value + 15], linewidth=5, color=[.8, .640, .4])
        plt.xticks(range(16))
        plt.tick_params(axis='y', labelsize=20)
        ax2 = fig.axes[0].twinx()
        ax2.bar(np.arange(6, 15), actual_value, lw=3, alpha=0.7, color='#659880')
        ax2.tick_params(axis='y', labelcolor='#659880', color='#659880')
        plt.yticks([0, 8, 16])
        ax2.set_ylim([0., 17])
        ax2.spines['right'].set_color('#659880')
        ax2.tick_params(axis='y', labelsize=20)
        fig.axes[0].spines['top'].set_visible(False)
        ax2.spines['top'].set_visible(False)
        fig.axes[0].spines['right'].set_visible(False)
        paths.extend(ctx.emit(fig, f'scaling_factor_vs_reward_H{h}-{ctx.subject}{suffix}.svg'))
    return paths








def _plot_true_shared_map_examples(ctx, latent_maps, suffix=''):
    """Plot the solver's latent shared map rather than a feature reconstruction."""
    attnWM_nospatial_mean = ctx.weightmaps['attnWM_nospatial_mean']
    walkable = ctx.walkable
    paths = []
    for j in [10, 20, 33]:
        d = 2
        for h in range(2):
            for f in [0, 1, 2, 4, 7, 9, 11, 15, 16, 17, 19, 22, 24, 26]:
                fig = plt.figure(figsize=(5, 6))
                sns.heatmap(walkable2map(attnWM_nospatial_mean[j][d, h, :, f], walkable, fill=np.nan), cbar=False)
                plt.title(f'J{j:02}D{d}H{h}F{f:02}')
                paths.extend(ctx.emit(fig, f'exampleweightmap_J{j:02}D{d}H{h}F{f:02}-{ctx.subject}{suffix}.svg'))

            shared_map = np.asarray(latent_maps[j])[h, d].squeeze()
            if shared_map.ndim != 1:
                raise ValueError(
                    f'Expected a one-dimensional shared map for J{j} D{d} H{h}; got {shared_map.shape}'
                )
            fig = plt.figure(figsize=(5, 6))
            sns.heatmap(walkable2map(shared_map, walkable, fill=np.nan), cbar=False)
            plt.title(f'J{j:02}D{d}H{h} shared map')
            paths.extend(ctx.emit(fig, f'examplesharedtmap_J{j:02}D{d}H{h}-{ctx.subject}{suffix}.svg'))
    return paths












def _plot_dist_model_shared_map_examples(ctx, cache_name, latentmaps, suffix=''):
    cache = ctx.figure_cache(cache_name)
    if 'example_recon' not in cache:
        raise ValueError(
            f'{cache_name} does not contain saved distance-model reconstructions. '
            'Regenerate it with analyze_dist_models(CONFIG, solver_name=<solver>, mode="recompute").'
        )

    walkable = ctx.walkable
    paths = []
    j = 10
    d = 2
    for dist_name in ('edist', 'ddist', 'mdist'):
        if dist_name not in cache['example_recon']:
            raise ValueError(f'{cache_name} is missing its saved {dist_name} reconstruction')
        recon_attnWM = cache['example_recon'][dist_name]
        for h in range(2):
            shared_map = _reconstructed_shared_map(recon_attnWM, latentmaps, j, d, h)
            fig = plt.figure(figsize=(5, 6))
            sns.heatmap(walkable2map(shared_map, walkable, fill=np.nan), cbar=False)
            plt.title(f'J{j:02}D{d}H{h} {dist_name} shared map')
            paths.extend(
                ctx.emit(fig, f'{dist_name}_recon_sharedmap_J{j:02}D{d}H{h}-{ctx.subject}{suffix}.svg')
            )
    return paths


def _reconstructed_shared_map(recon_attnWM, latentmaps, j, d, h):
    """Invert the saved affine feature reconstruction to recover its shared map."""
    _, W_feat, B_feat = latentmaps
    map_w = np.asarray(W_feat[j])[h, d].squeeze()
    map_b = np.asarray(B_feat[j])[h, d].squeeze()
    if map_w.ndim != 1 or map_b.ndim != 1 or map_w.shape != map_b.shape:
        raise ValueError(
            f'Unexpected fitted-map parameter shapes for J{j} D{d} H{h}: {map_w.shape}, {map_b.shape}'
        )

    feature = int(np.argmax(np.abs(map_w)))
    if not np.isfinite(map_w[feature]) or map_w[feature] == 0:
        raise ValueError(f'Cannot invert the reconstructed feature map for J{j} D{d} H{h}: zero or non-finite scale')

    feature_recon = np.asarray(recon_attnWM[j])[d, h, :, feature].squeeze()
    if feature_recon.ndim != 1:
        raise ValueError(
            f'Expected a one-dimensional reconstructed map for J{j} D{d} H{h}; got {feature_recon.shape}'
        )
    return (feature_recon - map_b[feature]) / map_w[feature]


def _plot_chunk_shared_map_example(ctx, cache_name, latentmaps, suffix=''):
    cache = ctx.figure_cache(cache_name)
    walkable = ctx.walkable
    paths = []
    j = 10
    d = 2
    for n, recon_attnWM in cache['example_recon'].items():
        for h in range(2):
            shared_map = _reconstructed_shared_map(recon_attnWM, latentmaps, j, d, h)
            fig = plt.figure(figsize=(5, 6))
            sns.heatmap(walkable2map(shared_map, walkable, fill=np.nan), cbar=False)
            plt.title(f'J{j:02}D{d}H{h} chunk shared map, n={n}')
            paths.extend(ctx.emit(fig, f'example_chunkmodel_sharedmap_n{n}_head{h}-{ctx.subject}{suffix}.svg'))
    return paths






def _observed_vs_shuffled_correlation_stats(observed, shuffled, condition_labels):
    observed = np.asarray(observed, dtype=float)
    shuffled = np.asarray(shuffled, dtype=float)
    if observed.ndim != 3:
        raise ValueError(
            'Observed reconstruction correlations must have shape '
            '(n_conditions, n_samples, 2 heads).'
        )
    expected_shape = (len(condition_labels), observed.shape[1], 2)
    if observed.shape != shuffled.shape:
        raise ValueError(
            f'Observed and shuffled reconstruction-correlation arrays must have the same shape; '
            f'got {observed.shape} and {shuffled.shape}'
        )
    if observed.ndim != 3 or observed.shape != expected_shape:
        raise ValueError(
            f'Expected reconstruction correlations shaped (n_conditions={len(condition_labels)}, n_samples, 2), '
            f'got {observed.shape}'
        )
    if observed.shape[1] < 2:
        raise ValueError(f'At least two paired samples are required, got {observed.shape[1]}')
    if not np.all(np.isfinite(observed)) or not np.all(np.isfinite(shuffled)):
        raise ValueError('Observed and shuffled reconstruction correlations must be finite')

    comparisons = []
    for condition_index, condition_label in enumerate(condition_labels):
        for head_index in range(2):
            difference = observed[condition_index, :, head_index] - shuffled[condition_index, :, head_index]
            test = stats.wilcoxon(
                observed[condition_index, :, head_index],
                shuffled[condition_index, :, head_index],
                alternative='two-sided',
            )
            comparisons.append({
                'condition': condition_label,
                'head': head_index + 1,
                'paired': True,
                'n_samples': int(observed.shape[1]),
                'difference_definition': 'observed - shuffled',
                'mean_observed': float(np.mean(observed[condition_index, :, head_index])),
                'mean_shuffled': float(np.mean(shuffled[condition_index, :, head_index])),
                'mean_difference': float(np.mean(difference)),
                'median_difference': float(np.median(difference)),
                'test_name': 'Wilcoxon signed-rank test, two-sided, paired test samples',
                'test_statistic': float(test.statistic),
                'p_value': float(test.pvalue),
            })
    return {
        'analysis_unit': 'test sample',
        'comparison': 'observed versus shuffled reconstruction correlation within each head and condition',
        'p_value_adjustment': 'none',
        'comparisons': comparisons,
    }


def _plot_reconstruction_correlation_boxplots(
        ctx, cache_name, observed_key, shuffled_key, condition_labels, output_stem, suffix=''):
    cache = ctx.figure_cache(cache_name)
    if observed_key not in cache or shuffled_key not in cache:
        raise ValueError(
            f'{cache_name} must contain {observed_key!r} and {shuffled_key!r}; '
            'regenerate the matching analysis cache with mode="recompute".'
        )
    observed = np.asarray(cache[observed_key], dtype=float)
    shuffled = np.asarray(cache[shuffled_key], dtype=float)
    stats_payload = _observed_vs_shuffled_correlation_stats(observed, shuffled, condition_labels)

    colors = ['#1967a6', '#e59a00']
    positions = np.arange(len(condition_labels), dtype=float)
    offsets = [-0.27, -0.09, 0.09, 0.27]
    box_specs = [
        (observed, 0, colors[0], '-'),
        (observed, 1, colors[1], '-'),
        (shuffled, 0, colors[0], '--'),
        (shuffled, 1, colors[1], '--'),
    ]
    whisker_bounds = np.array([
        np.percentile(values[condition_index, :, head_index], percentile)
        for values in (observed, shuffled)
        for condition_index in range(len(condition_labels))
        for head_index in range(2)
        for percentile in (5, 95)
    ])
    lower_bound, upper_bound = whisker_bounds.min(), whisker_bounds.max()
    margin = max(0.03, 0.06 * (upper_bound - lower_bound))

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for offset, (values, head_index, color, linestyle) in zip(offsets, box_specs):
        boxplot = ax.boxplot(
            [values[condition_index, :, head_index] for condition_index in range(len(condition_labels))],
            positions=positions + offset,
            widths=0.15,
            patch_artist=True,
            showfliers=False,
            manage_ticks=False,
            whis=(5, 95),
            boxprops={'color': color, 'linewidth': 2.6, 'linestyle': linestyle},
            medianprops={'color': color, 'linewidth': 2.8, 'linestyle': linestyle},
            whiskerprops={'color': color, 'linewidth': 2.4, 'linestyle': linestyle},
            capprops={'color': color, 'linewidth': 2.4, 'linestyle': linestyle},
        )
        for box in boxplot['boxes']:
            box.set_facecolor('none')

    ax.set_xticks(positions, condition_labels)
    ax.set_ylabel('Reconstruction correlation', fontsize=22)
    ax.set_xlim(positions[0] - 0.6, positions[-1] + 0.6)
    ax.set_ylim(lower_bound - margin, upper_bound + margin)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(axis='both', which='major', length=6, width=1.5, labelsize=20)
    ax.legend(
        handles=[
            Line2D([0], [0], color=colors[0], linewidth=2.0, label='Head 1'),
            Line2D([0], [0], color=colors[1], linewidth=2.0, label='Head 2'),
            Line2D([0], [0], color='black', linewidth=2.0, linestyle='-', label='Observed'),
            Line2D([0], [0], color='black', linewidth=2.0, linestyle='--', label='Shuffled'),
        ],
        frameon=False,
        fontsize=12,
        ncol=4,
        loc='lower center',
        bbox_to_anchor=(0.5, 1.01),
    )
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.16, top=0.84)
    paths = ctx.emit(fig, f'{output_stem}-{ctx.subject}{suffix}.svg')
    paths.extend(ctx.emit_json(_to_jsonable(stats_payload), f'{output_stem}_stats-{ctx.subject}{suffix}.json'))
    return paths


def _plot_dist_model_performance(ctx, cache_name, suffix=''):
    return _plot_reconstruction_correlation_boxplots(
        ctx,
        cache_name,
        'corrs_dist_by_sample',
        'corrs_dist_shuf_by_sample',
        ['Euclidean', 'Manhattan', 'Geodesic'],
        'distcorr',
        suffix=suffix,
    )






def _plot_chunk_model_performance(ctx, cache_name, suffix=''):
    return _plot_reconstruction_correlation_boxplots(
        ctx,
        cache_name,
        'corrs_chunk_by_sample',
        'corrs_rand_by_sample',
        ['8', '16', '32', '64'],
        'chunkcorr',
        suffix=suffix,
    )






def _plot_reviewer_examples(ctx, latentmaps, suffix=''):
    if ctx.subject != 'omega':
        print('cell33 skipped: original reviewer example cell is omega-only')
        return []
    model_ln = _require_ln(ctx)
    recon_sharemapWM, _, _ = latentmaps
    model_paras = ctx.model_paras[0]
    AttnMazeComp = ctx.weightmaps['AttnMazeComp']
    _, _, _, _, _, _, s_ref, a_ref = ctx.sample0
    ker_feat, b_attn, scales = compute_linearized_reconstruction_terms(
        ctx.model, model_ln, s_ref, a_ref, average_patch_positions=True
    )
    paths = []
    for i_eyefile, frames in [(10, [642, 228]), (3, [222])]:
        fn = ctx.fns_eye[i_eyefile]
        i_boardfile = np.where([fn[:18] in x for x in ctx.fns_board])[0][0]
        _, _, _, _, _, _, s_, a_ = prepare_data(i_boardfile, '', ctx.gamedata_path, device=ctx.device)
        reconl2 = recon_l2attn_multilinear(recon_sharemapWM, AttnMazeComp, model_paras, s_, a_, walkable=ctx.walkable)
        reconl2 = deformat(torch.Tensor(reconl2).softmax(-1))
        rollout_recon = recon_attn([], [], None, s_, a_, ker_feat, b_attn, i_model=None,
                                   walkable=ctx.walkable, scale=scales, l2attn_recon=reconl2,
                                   monkey=ctx.subject, datapath=ctx.intermediate_data_path)
        for i in frames:
            dat1 = s_[i:i + 1], a_[i:i + 1].long()
            plot_overlayed_attn_eye(dat1, rollout_recon[i], ctx.configs, mark_top5=True)
            paths.extend(ctx.emit(plt.gcf(), f'cell33_recon_eye{i_eyefile}_frame{i}-{ctx.subject}{suffix}.svg'))
            R1 = deformat(generate_attnrollout(ctx.model, dat1))
            plot_overlayed_attn_eye(dat1, R1, ctx.configs, mark_top5=True)
            paths.extend(ctx.emit(plt.gcf(), f'cell33_original_eye{i_eyefile}_frame{i}-{ctx.subject}{suffix}.svg'))
    return paths






def plot_cell34_reviewer_accuracy(ctx):
    acc = ctx.figure_cache('reviewer_response')
    fig = plt.figure(figsize=(5, 4))
    plt.bar(np.arange(3), acc)
    plt.xticks(np.arange(3), ['rep17', 'rep16', 'original'])
    plt.ylim([0, 1])
    plt.title(f'{acc[0]:.4f}, {acc[1]:.4f}, {acc[2]:.4f}')
    return ctx.emit(fig, f'cell34_reviewer_accuracy-{ctx.subject}.svg')


# Figure context and interactive plot dispatch relocated from main.py.

class AnalysisFigureContext(FigureContext):
    def __init__(self, config, output_format='pdf', save=True, show=False):
        self.analysis_config = config
        super().__init__(
            subject=config.subject,
            device=config.device,
            output_format=output_format,
            save=save,
            show=show,
            result_dir=config.result_path,
            model_files=config.model_files,
            model_path=config.model_path,
            intermediate_data_path=config.intermediate_data_path,
        )

    def _cache_path(self, name):
        return self.analysis_config.cache_path(name)

    def _cross_subject_cache_path(self, data_subject):
        return self.analysis_config.cache_path(f'cross_subject_distance_{self.subject}_on_{data_subject}')

    @property
    def results(self):
        if 'results' not in self._cache:
            payload = self._load_pickle(self.analysis_config.cache_path('results'), recompute_param='recompute_corr')
            keys = [
                'd_rollout', 'd_shuf', 'd_rollout_nonempty', 'd_shuf_nonempty',
                'd_top5_time', 't_js', 'corr_rollout', 'all_terms', 'Ar_all',
                'A_all', 'manip_corrs', 'nonempty_tok',
            ]
            self._cache['results'] = dict(zip(keys, payload))
        return self._cache['results']

    @property
    def latentmaps_feature_specific_weight(self):
        key = 'latentmaps_feature_specific_weight'
        if key not in self._cache:
            recon_sharemapWM, latent_maps, W_feat, B_feat = self._load_pickle(
                self.analysis_config.solver_cache_path('feature_specific_weight'),
                recompute_param='recompute_feature_specific_weight',
            )
            self._cache[key] = (recon_sharemapWM, W_feat, B_feat)
        return self._cache[key]

    def feature_specific_latent_maps(self):
        key = 'solver_latent_maps_feature_specific_weight'
        if key not in self._cache:
            payload = self._load_pickle(
                self.analysis_config.solver_cache_path('feature_specific_weight'),
                recompute_param='recompute_feature_specific_weight',
            )
            if not isinstance(payload, (tuple, list)) or len(payload) != 4:
                raise ValueError(
                    f'Expected a four-item feature-specific solver cache payload; got {type(payload).__name__}'
                )
            self._cache[key] = payload[1]
        return self._cache[key]

    def objattn(self, dataset):
        key = f'objattn_{dataset}'
        if key not in self._cache:
            self._cache[key] = self._load_pickle(
                self.analysis_config.cache_path(f'objattn_{dataset}'),
                recompute_param='recompute_weightmap',
            )
        return self._cache[key]

    def figure_cache(self, name):
        if name not in self._cache:
            recompute_param = FIGURE_CACHE_RECOMPUTE_PARAMS.get(name)
            solver_name = 'bilinear'
            for candidate in ('feature_specific_weight',):
                suffix = '' if candidate == 'bilinear' else f'_{candidate}'
                if suffix and (name.endswith(suffix) or f'{suffix}_' in name):
                    solver_name = candidate
                    break
            if solver_name != 'bilinear':
                if name.startswith('condensed_model_'):
                    recompute_param = f'recompute_condensed_model_{solver_name}'
                elif name.startswith('dist_recon_models'):
                    recompute_param = f'recompute_dist_models_{solver_name}'
                elif name.startswith('chunk_recon_models'):
                    recompute_param = f'recompute_chunk_models_{solver_name}'
            path = self.analysis_config.cache_path(name)
            if name.startswith('l2_reconpearsoncorr_tiles') and not os.path.exists(path):
                raise FileNotFoundError(
                    f'Missing cached analysis data: {path}\n'
                    'Generate it before plotting with:\n'
                    f'    l2_corr = analyze_l2_reconpearsoncorr(CONFIG, solver_name={solver_name!r}, mode="recompute")\n'
                    'or run the full reusable batch:\n'
                    "    analysis_outputs = run_all_reusable_analysis(CONFIG, mode=\"recompute\", solvers=('feature_specific_weight',))"
                )
            self._cache[name] = self._load_pickle(
                path,
                recompute_param=recompute_param,
            )
        return self._cache[name]

def plot_cell08_learning_curves(ctx): return plot_cell04_learning_curves(ctx)

def plot_cell09_modelperformance(ctx): return plot_cell05_modelperformance(ctx)

def plot_cell10_examples(ctx): return plot_cell06_examples(ctx)

def plot_cell11_correlation_statistics(ctx): return plot_cell07_correlation_statistics(ctx)

def plot_cross_subject(ctx): return plot_cell07_cross_subject(ctx)

def plot_cell12_nonempty_correlations(ctx): return plot_cell08_nonempty_correlations(ctx)

def plot_cell13_crosscorr(ctx): return plot_cell09_crosscorr(ctx)

def plot_cell14_saccade_probability(ctx): return plot_cell10_saccade_probability(ctx)

def plot_cell15_human_model(ctx): return plot_cell11_human_model(ctx)

def plot_cell16_rollout_components(ctx): return plot_cell12_rollout_components(ctx)

def plot_cell17_linearized(ctx): return plot_cell13_linearized(ctx)

def plot_cell18_mean_bottomup(ctx): return plot_cell14_mean_bottomup(ctx)

def plot_cell19_maze_comp(ctx): return plot_cell15_maze_comp(ctx)

def plot_cell20_l1_components(ctx): return plot_cell16_l1_components(ctx)

def plot_cell21_l1_weight_by_value(ctx): return plot_cell17_l1_weight_by_value(ctx)

def plot_cell22_manipulation(ctx): return plot_cell18_manipulation(ctx)

def plot_cell23_patch_vs_object(ctx): return plot_cell19_patch_vs_object(ctx)

def plot_cell24_example_weightmap(ctx): return plot_cell20_feature_specific_weight(
    ctx,
    ctx.latentmaps_feature_specific_weight,
    ctx.feature_specific_latent_maps(),
    solver_name='feature_specific_weight',
)

def plot_cell25_map_corr(ctx): return plot_cell21_map_corr(ctx)

def plot_cell26_condensed_recon_feature_specific_weight(ctx): return _plot_condensed_recon(ctx, 'condensed_model_recon_feature_specific_weight', suffix='_feature_specific_weight')

def plot_cell27_recon_crosscorr_feature_specific_weight(ctx): return _plot_recon_crosscorr(ctx, 'condensed_model_crosscorr_feature_specific_weight', suffix='_feature_specific_weight')

def plot_cell28_l2_reconpearsoncorr_feature_specific_weight(ctx): return _plot_l2_reconpearsoncorr(ctx, 'l2_reconpearsoncorr_tiles_feature_specific_weight', suffix='_feature_specific_weight')

def plot_cell29_alternative_models(ctx): return plot_cell24_alternative_models(ctx)

def plot_cell29_alternative_models_boxplot(ctx): return plot_cell24_alternative_models_boxplot(ctx)

def plot_cell30_slope_models(ctx): return plot_cell25_slope_models(ctx)

def plot_cell31_mapnorm(ctx): return plot_cell26_mapnorm(ctx)

def plot_cell32_scaling_factor_feature_specific_weight(ctx): return _plot_scaling_factor(ctx, ctx.latentmaps_feature_specific_weight, suffix='_feature_specific_weight', shared_across_heads=True)

def plot_cell33_shared_map_examples_feature_specific_weight(ctx): return _plot_true_shared_map_examples(ctx, ctx.feature_specific_latent_maps(), suffix='_feature_specific_weight')

def plot_cell34_latent_heuristics_feature_specific_weight(ctx): return _plot_dist_model_shared_map_examples(ctx, 'dist_recon_models_feature_specific_weight_samplewise', ctx.latentmaps_feature_specific_weight, suffix='_feature_specific_weight')

def plot_cell35_chunk_example_feature_specific_weight(ctx): return _plot_chunk_shared_map_example(ctx, 'chunk_recon_models_feature_specific_weight_samplewise', ctx.latentmaps_feature_specific_weight, suffix='_feature_specific_weight')

def plot_cell36_dist_model_performance_feature_specific_weight(ctx): return _plot_dist_model_performance(ctx, 'dist_recon_models_feature_specific_weight_samplewise', suffix='_feature_specific_weight')

def plot_cell37_chunk_model_performance_feature_specific_weight(ctx): return _plot_chunk_model_performance(ctx, 'chunk_recon_models_feature_specific_weight_samplewise', suffix='_feature_specific_weight')

def plot_cell38_reviewer_examples_feature_specific_weight(ctx): return _plot_reviewer_examples(ctx, ctx.latentmaps_feature_specific_weight, suffix='_feature_specific_weight')

def plot_cell39_reviewer_accuracy(ctx): return plot_cell34_reviewer_accuracy(ctx)

PLOT_FUNCTIONS = {
    'cell08_learning_curves': plot_cell08_learning_curves,
    'cell09_modelperformance': plot_cell09_modelperformance,
    'cell10_examples': plot_cell10_examples,
    'cell11_correlation_statistics': plot_cell11_correlation_statistics,
    'cross_subject': plot_cross_subject,
    'cell12_nonempty_correlations': plot_cell12_nonempty_correlations,
    'cell13_crosscorr': plot_cell13_crosscorr,
    'cell14_saccade_probability': plot_cell14_saccade_probability,
    'cell15_human_model': plot_cell15_human_model,
    'cell16_rollout_components': plot_cell16_rollout_components,
    'cell17_linearized': plot_cell17_linearized,
    'cell18_mean_bottomup': plot_cell18_mean_bottomup,
    'cell19_maze_comp': plot_cell19_maze_comp,
    'cell20_l1_components': plot_cell20_l1_components,
    'cell21_l1_weight_by_value': plot_cell21_l1_weight_by_value,
    'cell22_manipulation': plot_cell22_manipulation,
    'cell23_patch_vs_object': plot_cell23_patch_vs_object,
    'cell24_example_weightmap': plot_cell24_example_weightmap,
    'cell25_map_corr': plot_cell25_map_corr,
    'cell26_condensed_recon_feature_specific_weight': plot_cell26_condensed_recon_feature_specific_weight,
    'cell27_recon_crosscorr_feature_specific_weight': plot_cell27_recon_crosscorr_feature_specific_weight,
    'cell28_l2_reconpearsoncorr_feature_specific_weight': plot_cell28_l2_reconpearsoncorr_feature_specific_weight,
    'cell29_alternative_models': plot_cell29_alternative_models,
    'cell29_alternative_models_boxplot': plot_cell29_alternative_models_boxplot,
    'cell30_slope_models': plot_cell30_slope_models,
    'cell31_mapnorm': plot_cell31_mapnorm,
    'cell32_scaling_factor_feature_specific_weight': plot_cell32_scaling_factor_feature_specific_weight,
    'cell33_shared_map_examples_feature_specific_weight': plot_cell33_shared_map_examples_feature_specific_weight,
    'cell34_latent_heuristics_feature_specific_weight': plot_cell34_latent_heuristics_feature_specific_weight,
    'cell35_chunk_example_feature_specific_weight': plot_cell35_chunk_example_feature_specific_weight,
    'cell36_dist_model_performance_feature_specific_weight': plot_cell36_dist_model_performance_feature_specific_weight,
    'cell37_chunk_model_performance_feature_specific_weight': plot_cell37_chunk_model_performance_feature_specific_weight,
    'cell38_reviewer_examples_feature_specific_weight': plot_cell38_reviewer_examples_feature_specific_weight,
    'cell39_reviewer_accuracy': plot_cell39_reviewer_accuracy,
}

def plot_named(name, ctx):
    if name not in PLOT_FUNCTIONS:
        raise KeyError(f'Unknown plot name {name!r}. Available: {sorted(PLOT_FUNCTIONS)}')
    return PLOT_FUNCTIONS[name](ctx)
