"""Repository-local candidate-generation backend.

This module preserves the candidate-generation computation from the vendored implementation while replacing external project-path injection with package-relative imports.
"""

from __future__ import annotations

import gc
import multiprocessing as mp
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch


def cleanup_cuda(tag: str='') -> None:
    """Best-effort cleanup after each class/sample to reduce CPU/CUDA cache accumulation."""
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass

def split_numpy_into_chunks(array: np.ndarray, num_chunks: int) -> List[np.ndarray]:
    chunks = np.array_split(array, num_chunks, axis=0)
    return [chunk for chunk in chunks if chunk.shape[0] > 0]

class GradPUCommon:

    def __init__(self, dataset_name: str) -> None:
        self.dataset_name = dataset_name
        from einops import rearrange
        from .vendor.gradpu.models.utils import FPS, extract_knn_patch, midpoint_interpolate, normalize_point_cloud
        from .vendor.gradpu.args.pu1k_args import parse_pu1k_args
        from .vendor.gradpu.args.pugan_args import parse_pugan_args
        self.rearrange = rearrange
        self.FPS = FPS
        self.extract_knn_patch = extract_knn_patch
        self.midpoint_interpolate = midpoint_interpolate
        self.normalize_point_cloud = normalize_point_cloud
        old_argv = sys.argv[:]
        try:
            sys.argv = [old_argv[0]]
            if dataset_name == 'pu1k':
                self.args = parse_pu1k_args()
            elif dataset_name == 'pugan':
                self.args = parse_pugan_args()
            else:
                raise ValueError('dataset_name 只能是 pu1k 或 pugan')
        finally:
            sys.argv = old_argv

def prepare_patch_chunks_for_multi_gpu(points_np: np.ndarray, up_rate: int, dataset_name: str, master_device: str, num_gpus: int) -> Dict:
    common = GradPUCommon(dataset_name=dataset_name)
    args = common.args
    args.up_rate = int(up_rate)
    with torch.no_grad():
        input_pcd = torch.from_numpy(points_np).float().to(master_device)
        input_pcd = common.rearrange(input_pcd, 'n c -> c n').contiguous().unsqueeze(0)
        input_pcd, input_centroid, input_furthest_distance = common.normalize_point_cloud(input_pcd)
        interpolated_pcd = common.midpoint_interpolate(args, input_pcd)
        pcd_pts_num = interpolated_pcd.shape[-1]
        patch_pts_num = args.num_points * 4
        sample_num = int(pcd_pts_num / patch_pts_num * args.patch_rate)
        if sample_num <= 0:
            sample_num = 1
        seed = common.FPS(interpolated_pcd, sample_num)
        patches = common.extract_knn_patch(patch_pts_num, interpolated_pcd, seed)
        patches, patch_centroid, patch_furthest_distance = common.normalize_point_cloud(patches)
        patches_np = patches.detach().cpu().numpy().astype(np.float32)
        patch_centroid_np = patch_centroid.detach().cpu().numpy().astype(np.float32)
        patch_furthest_np = patch_furthest_distance.detach().cpu().numpy().astype(np.float32)
        input_centroid_np = input_centroid.detach().cpu().numpy().astype(np.float32)
        input_furthest_np = input_furthest_distance.detach().cpu().numpy().astype(np.float32)
        output_pts_num = int(interpolated_pcd.shape[-1])
    chunks_patches = split_numpy_into_chunks(patches_np, num_gpus)
    chunks_centroid = split_numpy_into_chunks(patch_centroid_np, num_gpus)
    chunks_furthest = split_numpy_into_chunks(patch_furthest_np, num_gpus)
    return {'chunks_patches': chunks_patches, 'chunks_centroid': chunks_centroid, 'chunks_furthest': chunks_furthest, 'output_pts_num': output_pts_num, 'input_centroid_np': input_centroid_np, 'input_furthest_np': input_furthest_np}

def merge_updated_chunks_and_finalize(updated_patch_chunks: List[np.ndarray], output_pts_num: int, input_centroid_np: np.ndarray, input_furthest_np: np.ndarray, master_device: str) -> np.ndarray:
    from einops import rearrange
    from .vendor.gradpu.models.utils import FPS
    updated_patch_full = np.concatenate(updated_patch_chunks, axis=0).astype(np.float32)
    updated_patch_full_t = torch.from_numpy(updated_patch_full).float().to(master_device)
    updated_pcd = rearrange(updated_patch_full_t, 'b c n -> c (b n)').contiguous()
    updated_pcd = FPS(updated_pcd.unsqueeze(0), output_pts_num)
    input_centroid = torch.from_numpy(input_centroid_np).float().to(master_device)
    input_furthest = torch.from_numpy(input_furthest_np).float().to(master_device)
    updated_pcd = input_centroid + updated_pcd * input_furthest
    updated_pcd = rearrange(updated_pcd.squeeze(0), 'c n -> n c').contiguous()
    return updated_pcd.detach().cpu().numpy().astype(np.float32)

def patch_worker_loop(worker_rank: int, gpu_id: int, ckpt_path_str: str, dataset_name: str, input_queue, output_queue):
    pid = os.getpid()
    device = f'cuda:{gpu_id}'
    try:
        print(f'[Worker-{worker_rank} | PID {pid} | GPU {gpu_id}] 启动中，准备常驻加载模型。', flush=True)
        torch.cuda.set_device(gpu_id)
        ckpt_path = Path(ckpt_path_str)
        from .vendor.gradpu.models.P2PNet import P2PNet
        from .vendor.gradpu.args.pu1k_args import parse_pu1k_args
        from .vendor.gradpu.args.pugan_args import parse_pugan_args
        old_argv = sys.argv[:]
        try:
            sys.argv = [old_argv[0]]
            if dataset_name == 'pu1k':
                args = parse_pu1k_args()
            elif dataset_name == 'pugan':
                args = parse_pugan_args()
            else:
                raise ValueError('dataset_name 只能是 pu1k 或 pugan')
        finally:
            sys.argv = old_argv
        model = P2PNet(args).to(device)
        state_dict = torch.load(str(ckpt_path), map_location=device)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        for param in model.parameters():
            param.requires_grad = False
        output_queue.put({'type': 'worker_ready', 'ok': True, 'worker_rank': worker_rank, 'gpu_id': gpu_id, 'pid': pid})
        print(f'[Worker-{worker_rank} | PID {pid} | GPU {gpu_id}] 已常驻，就绪。', flush=True)
    except Exception as e:
        output_queue.put({'type': 'worker_ready', 'ok': False, 'worker_rank': worker_rank, 'gpu_id': gpu_id, 'pid': pid, 'error': f'{e}\\n{traceback.format_exc()}'})
        print(f'[Worker-{worker_rank} | PID {pid} | GPU {gpu_id}] 启动失败 | 错误={e}', flush=True)
        return
    while True:
        task = input_queue.get()
        if task is None:
            print(f'[Worker-{worker_rank} | PID {pid} | GPU {gpu_id}] 收到退出信号，准备结束。', flush=True)
            break
        chunk_index = int(task['chunk_index'])
        sample_tag = str(task['sample_tag'])
        patches_np = task['patches_np']
        centroid_np = task['centroid_np']
        furthest_np = task['furthest_np']
        try:
            patch_chunk = torch.from_numpy(patches_np).float().to(device)
            centroid_chunk = torch.from_numpy(centroid_np).float().to(device)
            furthest_chunk = torch.from_numpy(furthest_np).float().to(device)
            updated_patch = patch_chunk.clone()
            updated_patch.requires_grad = True
            with torch.no_grad():
                global_feats, local_feats = model.extract_feature(patch_chunk)
            for _ in range(args.num_iterations):
                if updated_patch.grad is not None:
                    updated_patch.grad.zero_()
                pred_p2p = model.regress_distance(patch_chunk, updated_patch, global_feats, local_feats)
                if args.truncate_distance is True:
                    pred_p2p = torch.clamp(pred_p2p, max=args.max_dist)
                loss = pred_p2p.mean()
                loss.backward()
                with torch.no_grad():
                    gradient = updated_patch.grad.detach()
                    updated_patch = updated_patch - args.test_step_size * gradient
                updated_patch = updated_patch.detach().requires_grad_(True)
                del pred_p2p, loss, gradient
            updated_patch = centroid_chunk + updated_patch * furthest_chunk
            updated_patch_np = updated_patch.detach().cpu().numpy().astype(np.float32)
            output_queue.put({'type': 'chunk_result', 'ok': True, 'chunk_index': chunk_index, 'worker_rank': worker_rank, 'gpu_id': gpu_id, 'sample_tag': sample_tag, 'updated_patch_np': updated_patch_np})
            del patch_chunk, centroid_chunk, furthest_chunk, updated_patch, global_feats, local_feats
            cleanup_cuda(f'worker {worker_rank} finished {sample_tag}')
        except Exception as e:
            output_queue.put({'type': 'chunk_result', 'ok': False, 'chunk_index': chunk_index, 'worker_rank': worker_rank, 'gpu_id': gpu_id, 'sample_tag': sample_tag, 'error': f'{e}\\n{traceback.format_exc()}'})
        finally:
            cleanup_cuda(f'worker {worker_rank} finally')
    try:
        del model
    except Exception:
        pass
    cleanup_cuda(f'worker {worker_rank} exit')

def start_patch_workers(ckpt_path: Path, dataset_name: str, gpu_ids: List[int]) -> Dict:
    if len(gpu_ids) == 0:
        raise ValueError('至少需要一张 GPU')
    ctx = mp.get_context('spawn')
    output_queue = ctx.Queue()
    input_queues = []
    processes = []
    for worker_rank, gpu_id in enumerate(gpu_ids):
        input_queue = ctx.Queue()
        p = ctx.Process(target=patch_worker_loop, args=(worker_rank, gpu_id, str(ckpt_path), dataset_name, input_queue, output_queue))
        p.start()
        input_queues.append(input_queue)
        processes.append(p)
    ready_results = []
    for _ in range(len(gpu_ids)):
        msg = output_queue.get()
        ready_results.append(msg)
    failed = [x for x in ready_results if x.get('type') != 'worker_ready' or not x.get('ok', False)]
    if failed:
        try:
            for q in input_queues:
                q.put(None)
        except Exception:
            pass
        for p in processes:
            p.join(timeout=3)
            if p.is_alive():
                p.terminate()
                p.join()
        errors = '\n\n'.join([f"[worker_rank {x.get('worker_rank')} | gpu {x.get('gpu_id')}]\n{x.get('error', '未知错误')}" for x in failed])
        raise RuntimeError(f'常驻 worker 启动失败:\n{errors}')
    ready_results = sorted(ready_results, key=lambda x: int(x['worker_rank']))
    for x in ready_results:
        print(f"[Main] 常驻 worker 就绪 | worker_rank={x['worker_rank']} | gpu={x['gpu_id']} | pid={x['pid']}", flush=True)
    return {'ctx': ctx, 'gpu_ids': gpu_ids, 'input_queues': input_queues, 'output_queue': output_queue, 'processes': processes}

def stop_patch_workers(worker_pool: Dict) -> None:
    if worker_pool is None:
        return
    for q in worker_pool['input_queues']:
        try:
            q.put(None)
        except Exception:
            pass
    for p in worker_pool['processes']:
        p.join(timeout=30)
        if p.is_alive():
            p.terminate()
            p.join()

def multi_gpu_gradpu_upsample_once(points_np: np.ndarray, up_rate: int, dataset_name: str, worker_pool: Dict, sample_tag: str) -> np.ndarray:
    gpu_ids = worker_pool['gpu_ids']
    input_queues = worker_pool['input_queues']
    output_queue = worker_pool['output_queue']
    if len(gpu_ids) == 0:
        raise ValueError('至少需要一张 GPU')
    master_gpu = worker_pool['gpu_ids'][0]
    master_device = f'cuda:{master_gpu}'
    prep = prepare_patch_chunks_for_multi_gpu(points_np=points_np, up_rate=up_rate, dataset_name=dataset_name, master_device=master_device, num_gpus=len(gpu_ids))
    chunks_patches = prep['chunks_patches']
    chunks_centroid = prep['chunks_centroid']
    chunks_furthest = prep['chunks_furthest']
    num_chunks = len(chunks_patches)
    print(f'[Main] 当前样本切成 {num_chunks} 个 patch 分块，将在 {min(len(gpu_ids), num_chunks)} 张卡上并行更新。 | sample={sample_tag}', flush=True)
    for chunk_index in range(num_chunks):
        worker_rank = chunk_index % len(input_queues)
        input_queues[worker_rank].put({'chunk_index': chunk_index, 'sample_tag': sample_tag, 'patches_np': chunks_patches[chunk_index], 'centroid_np': chunks_centroid[chunk_index], 'furthest_np': chunks_furthest[chunk_index]})
    results = []
    for _ in range(num_chunks):
        msg = output_queue.get()
        if msg.get('type') != 'chunk_result':
            raise RuntimeError(f'收到异常消息类型: {msg}')
        if msg.get('sample_tag') != sample_tag:
            raise RuntimeError(f"收到不属于当前样本的结果: current_sample={sample_tag}, got_sample={msg.get('sample_tag')}")
        results.append(msg)
    failed = [r for r in results if not r['ok']]
    if failed:
        errors = '\n\n'.join([f"[chunk {r['chunk_index']} | worker_rank {r['worker_rank']} | gpu {r['gpu_id']}]\n{r['error']}" for r in failed])
        raise RuntimeError(f'多卡 patch 更新失败:\n{errors}')
    results = sorted(results, key=lambda x: x['chunk_index'])
    updated_patch_chunks = [r['updated_patch_np'] for r in results]
    upsampled_np = merge_updated_chunks_and_finalize(updated_patch_chunks=updated_patch_chunks, output_pts_num=prep['output_pts_num'], input_centroid_np=prep['input_centroid_np'], input_furthest_np=prep['input_furthest_np'], master_device=master_device)
    return upsampled_np
