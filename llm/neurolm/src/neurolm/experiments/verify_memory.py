"""Portable historical recipe. See docs/TRAINING.md for data and numerical limitations."""
from __future__ import annotations

from ..paths import WORK_DIR, TOKENIZER_PATH, PRIVATE_DATA_DIR, checkpoint_source
from ..checkpoint import load_payload, resolve_legacy
from ..download import sha256_file
import gc
import hashlib
import json
import math
import pathlib
import re
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = WORK_DIR
from . import train_hippocampal_incremental_v2_20261130 as loader
from . import train_hippocampal_neurogenesis as base
from .finetune_qq_80k_alignment import eval_align_val
from .train_full_human_scale import eval_ppl_2k

OUT = ROOT / 'hippocampal_incremental_continuation_v2_20261130'
MODES = ('intact', 'reset_hippocampus', 'reset_all', 'bypass_hippocampus')


def save_report(report):
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / 'verified_evaluation.json'
    tmp = dest.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(dest)


def init_state(model, batch):
    neo = [tuple(torch.zeros(batch, b.n_neurons, device='cuda', dtype=torch.float32)
                 for _ in range(3)) for b in model.neocortex.bands]
    hipp = []
    for unit in model.hippocampus:
        matrix = torch.zeros(batch, unit.n_heads, unit.head_dim, unit.head_dim,
                             device='cuda', dtype=torch.float32)
        buf = torch.zeros(batch, unit.n_neurons, 4, device='cuda', dtype=torch.bfloat16)
        hipp.append((matrix, buf, buf.clone()))
    return neo, hipp


def hipp_step(unit, x, state):
    matrix, q_buf, k_buf = state
    batch = x.shape[0]
    h = unit.ec_norm(x)
    raw_q, raw_k, raw_v = unit.ec_qkv(h).chunk(3, dim=-1)
    q_buf = torch.cat((q_buf[:, :, 1:], raw_q.unsqueeze(-1)), dim=-1)
    k_buf = torch.cat((k_buf[:, :, 1:], raw_k.unsqueeze(-1)), dim=-1)
    q = (q_buf * unit.theta_conv_q.weight[:, 0, :]).sum(dim=-1)
    p = (k_buf * unit.theta_conv_k.weight[:, 0, :]).sum(dim=-1)
    q = unit._dg_sparse_code(q.view(batch, unit.n_heads, 1, unit.head_dim)).squeeze(2)
    p = unit._dg_sparse_code(p.view(batch, unit.n_heads, 1, unit.head_dim)).squeeze(2)
    value = raw_v.float().view(batch, unit.n_heads, unit.head_dim)
    eta = torch.sigmoid(unit.ec_ach_gate(h).float()).view(batch, unit.n_heads, 1)
    decay = torch.sigmoid(unit.ca3_lam_logit).view(1, unit.n_heads, 1, 1)
    matrix = decay * matrix
    prediction = torch.einsum('bhij,bhj->bhi', matrix, p)
    matrix = matrix + torch.einsum('bhi,bhj->bhij', eta * (value - prediction), p)
    read = torch.einsum('bhij,bhj->bhi', matrix, q).reshape(batch, unit.n_neurons).to(x.dtype)
    output = x + unit.ca1_out(unit.ca1_norm(read) * F.silu(unit.ec_ca1_gate(h)))
    return output, (matrix, q_buf, k_buf)


def token_step(model, tokens, state, bypass):
    neo, hipp = state
    x = model.neocortex.in_embed(tokens)
    for index, band in enumerate(model.neocortex.bands):
        x, neo[index] = band.step_o1(x, neo[index])
    for index, unit in enumerate(model.hippocampus):
        projected, hipp[index] = hipp_step(unit, x, hipp[index])
        x = torch.where(bypass[:, None], x, projected)
    return model.neocortex.norm_out(x), (neo, hipp)


def fork_for_ablation(state, trials):
    groups = []
    for kind, collection in enumerate(state):
        new = []
        for values in collection:
            merged = []
            for value in values:
                normal, off = value[:trials], value[trials:]
                zeros = torch.zeros_like(normal)
                keep_hipp = normal if kind == 0 else zeros
                merged.append(torch.cat((normal, keep_hipp, zeros, off), dim=0))
            new.append(tuple(merged))
        groups.append(new)
    return tuple(groups)


def clone_state(state):
    return tuple([tuple(value.clone() for value in values) for values in collection]
                 for collection in state)


def output_logits(model, hidden):
    return F.linear(hidden, model.neocortex.in_embed.weight).float()


def make_cases(tok, noise_arr, length, trials=16):
    rng = np.random.default_rng(915001 + length)
    grouped = {}
    for name in base.NAMES_POOL:
        query = tok.encode(f'\n问：{name}的暗号是什么？\n答：').ids
        grouped.setdefault(len(query), []).append((name, query))
    pool = max(grouped.values(), key=len)
    rows = []
    for pair in range(trials // 2):
        choices = rng.choice(len(pool), 2, replace=False)
        first, second = [pool[int(index)] for index in choices]
        ask_first = bool(rng.integers(0, 2))
        query = first[1] if ask_first else second[1]
        fixed = int(rng.integers(0, len(base.ITEMS_POOL)))
        start = int(rng.integers(0, len(noise_arr) - length - 8))
        for variant in range(2):
            item_index = (fixed + variant * 7) % len(base.ITEMS_POOL)
            value = base.ITEMS_POOL[item_index] + str(int(rng.integers(100, 1000)))
            other = base.ITEMS_POOL[(fixed + 13) % len(base.ITEMS_POOL)] + '347'
            v1, v2 = (value, other) if ask_first else (other, value)
            fact1 = tok.encode(f'\n【记忆】{first[0]}的暗号是{v1}。\n').ids
            fact2 = tok.encode(f'\n【记忆】{second[0]}的暗号是{v2}。\n').ids
            count = length - len(query) - len(fact1) - len(fact2)
            noise = noise_arr[start:start + count].tolist()
            one, two = max(4, count // 12), max(24, count // 3)
            prefix = noise[:one] + fact1 + noise[one:two] + fact2 + noise[two:]
            rows.append({'pair': pair, 'prefix': prefix, 'query': query,
                         'answer': value, 'answer_ids': tok.encode(value).ids + [base.EOS_ID]})
    assert all(len(row['prefix']) + len(row['query']) == length for row in rows)
    assert len({len(row['prefix']) for row in rows}) == 1
    return rows


def decode_chunkwise(model, rows, tok):
    ids = torch.tensor([row['prefix'] + row['query'] for row in rows], device='cuda')
    generated, done = [[] for _ in rows], [False] * len(rows)
    for _ in range(10):
        last = model.forward_hidden(ids)[:, -1]
        nxt = output_logits(model, last).argmax(-1)
        for index, token in enumerate(nxt.tolist()):
            if not done[index] and token != base.EOS_ID:
                generated[index].append(token)
            done[index] = done[index] or token == base.EOS_ID
        if all(done):
            break
        ids = torch.cat((ids, nxt[:, None]), dim=1)
    return [tok.decode(row).strip() for row in generated]


def summarize_predictions(rows, predictions, nlls=None):
    output = []
    for index, (row, pred) in enumerate(zip(rows, predictions)):
        target = row['answer']
        entity = re.sub(r'\d+$', '', target)
        digits = re.search(r'\d+$', target).group(0)
        output.append({'target': target, 'pred': pred, 'exact': pred.rstrip('。') == target,
                       'entity_hit': entity in pred, 'digits_hit': digits in pred,
                       'answer_nll': None if nlls is None else nlls[index]})
    result = {'trials': len(output), 'examples': output}
    for field in ('exact', 'entity_hit', 'digits_hit'):
        result[field + '_hits'] = sum(row[field] for row in output)
        result[field + '_pct'] = 100 * result[field + '_hits'] / len(output)
    if nlls is not None:
        result['mean_answer_nll'] = sum(nlls) / len(nlls)
    return result


def teacher_nll(model, rows, logits, state, bypass):
    answers = [row['answer_ids'] for row in rows] * len(MODES)
    max_len = max(map(len, answers))
    labels = torch.full((len(answers), max_len), base.EOS_ID, device='cuda', dtype=torch.long)
    lengths = torch.tensor([len(row) for row in answers], device='cuda')
    for index, answer in enumerate(answers):
        labels[index, :len(answer)] = torch.tensor(answer, device='cuda')
    total = torch.zeros(len(answers), device='cuda')
    for index in range(max_len):
        losses = F.cross_entropy(logits, labels[:, index], reduction='none')
        total += losses * (index < lengths)
        if index + 1 < max_len:
            hidden, state = token_step(model, labels[:, index], state, bypass)
            logits = output_logits(model, hidden)
    return (total / lengths).tolist()


def stream_audit(model, rows, tok):
    count = len(rows)
    prefix = torch.tensor([row['prefix'] for row in rows] * 2, device='cuda')
    query = torch.tensor([row['query'] for row in rows] * 4, device='cuda')
    state = init_state(model, count * 2)
    bypass = torch.arange(count * 2, device='cuda') >= count
    for index in range(prefix.shape[1]):
        _, state = token_step(model, prefix[:, index], state, bypass)
    state = fork_for_ablation(state, count)
    bypass = torch.arange(count * 4, device='cuda') >= count * 3
    for index in range(query.shape[1]):
        hidden, state = token_step(model, query[:, index], state, bypass)
    logits = output_logits(model, hidden)
    nlls = teacher_nll(model, rows, logits, clone_state(state), bypass)
    generated, done = [[] for _ in range(count * 4)], [False] * (count * 4)
    for _ in range(10):
        nxt = logits.argmax(-1)
        for index, token in enumerate(nxt.tolist()):
            if not done[index] and token != base.EOS_ID:
                generated[index].append(token)
            done[index] = done[index] or token == base.EOS_ID
        if all(done):
            break
        hidden, state = token_step(model, nxt, state, bypass)
        logits = output_logits(model, hidden)
    result = {}
    for index, mode in enumerate(MODES):
        sl = slice(count * index, count * (index + 1))
        predictions = [tok.decode(row).strip() for row in generated[sl]]
        result[mode] = summarize_predictions(rows, predictions, nlls[sl])
    return result


def verify_reference_step(model, tok):
    state = init_state(model, 1)
    reference = clone_state(state)
    errors = []
    bypass = torch.zeros(1, dtype=torch.bool, device='cuda')
    for token in tok.encode('【记忆】林宇的暗号是蓝鲸482。问：林宇的暗号是什么？答：').ids:
        tokens = torch.tensor([token], device='cuda')
        hidden, state = token_step(model, tokens, state, bypass)
        x = model.neocortex.in_embed(tokens)
        for index, band in enumerate(model.neocortex.bands):
            x, reference[0][index] = band.step_o1(x, reference[0][index])
        for index, unit in enumerate(model.hippocampus):
            x, reference[1][index] = unit.step_o1(x, reference[1][index])
        expected = model.neocortex.norm_out(x)
        errors.append(float((hidden.float() - expected.float()).abs().max()))
    maximum = max(errors)
    if maximum > 0.001:
        raise RuntimeError(f'Batched audit step differs from production: {maximum}')
    return {'batch1_max_hidden_abs_error': maximum, 'checked_tokens': len(errors)}


@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision('high')
    torch.manual_seed(20261130)
    tok = base.Tokenizer.from_file(str(base.TOK_PATH))
    pt = np.load(base.ARR_PATH)
    pt_val = pt[int(len(pt) * 0.98):]
    qq_val = np.load(ROOT / 'qq_puretext_val_16k.npy')
    meta = json.loads((ROOT / 'pretrain_full_16k.meta.json').read_text())
    full_pt = np.memmap(ROOT / 'pretrain_full_16k.bin', dtype=np.uint16, mode='r', shape=(meta['n_tokens'],))
    full_val = full_pt[int(len(full_pt) * 0.99):]
    hq = load_payload(ROOT / 'qq_hq_substance_align_samples.pt', map_location='cpu', weights_only=True)['val']
    cases = {length: make_cases(tok, qq_val, length) for length in (256, 1024, 4096)}
    paths = {'source': ROOT / 'cortico_hipp_qq_hq_3ep_best_fp16.pt',
             'v1_latest': ROOT / 'hippocampal_incremental_continuation_20261130/latest.pt',
             'v2_best': OUT / 'best.pt', 'v2_latest': OUT / 'latest.pt'}
    report = {'checkpoints': {}, 'streaming_state_ablation': {},
              'protocol': {'seed_base': 915001, 'memory_trials_per_length': 16,
                           'memory_task': 'two-entity binding; paired changed target values; unseen random seed',
                           'reset_boundary': 'after all facts/noise, immediately before the question',
                           'language_eval': 'identical arrays/slices/response masks per checkpoint',
                           'hq_val_examples': 512, 'pt256_batches': 16, 'pt2048_batches': 16},
              'training_limitations': ['Both training stages reset state at each independent 1024-token example; no cross-example state carry.',
                                       'V1 microbatch indexing omitted PT/SFT replay; V2 fixes sample rotation.',
                                       'Neo LR scale is applied twice in historical scripts: V1 peak=1.8e-5; V2 peak=9e-6. Hipp V2 peak=4e-4.',
                                       'Historical latest.pt contains FP16 weights but no optimizer/RNG; not an exact optimizer resume.',
                                       'Training best.pt chosen using only 12 fixed recall examples; final tests use a separate seed.',
                                       'Earlier 21.44 PPL used the full pretrain 2K protocol and cannot be compared with PT256.',
                                       'No inference of biological equivalence or autonomous thinking from these tests.']}
    start = time.time()
    for name, path in paths.items():
        loader.SOURCE_CKPT = path
        model = loader.load_model('cuda:0').eval()
        actual = resolve_legacy(path)
        artifact = actual / 'model.safetensors' if actual.is_dir() else actual
        item = {'path': str(actual), 'sha256': sha256_file(artifact),
                'pt256_ppl': base.eval_model_ppl(model, pt_val, 'cuda:0', seq_len=256, n_batches=16),
                'qq512_ppl': base.eval_model_ppl(model, qq_val, 'cuda:0', seq_len=512, n_batches=16),
                'full_pt2048_ppl': eval_ppl_2k(model, full_val, 'cuda:0', seq_len=2048, n_batches=16),
                'hq_response_ppl': eval_align_val(model, hq, 'cuda:0', n_batches=32),
                'chunkwise_recall': {}}
        for length, rows in cases.items():
            predictions = decode_chunkwise(model, rows, tok)
            item['chunkwise_recall'][str(length)] = summarize_predictions(rows, predictions)
        report['checkpoints'][name] = item
        save_report(report)
        print('LANGUAGE', name, json.dumps({k: v for k, v in item.items() if k.endswith('ppl')}, ensure_ascii=False), flush=True)
        if name == 'v2_latest':
            report['reference_step_validation'] = verify_reference_step(model, tok)
            for length, rows in cases.items():
                one_start = time.time()
                result = stream_audit(model, rows, tok)
                report['streaming_state_ablation'][str(length)] = result
                save_report(report)
                brief = {mode: {k: v for k, v in data.items() if k != 'examples'} for mode, data in result.items()}
                print('STREAM', length, json.dumps(brief), 'seconds', round(time.time()-one_start, 2), flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
    report['elapsed_sec'] = round(time.time()-start, 2)
    save_report(report)
    print('DONE', str(OUT / 'verified_evaluation.json'), report['elapsed_sec'], flush=True)


if __name__ == '__main__':
    main()

