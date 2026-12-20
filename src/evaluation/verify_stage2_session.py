"""Reusable independent verifier and compact-bundle extractor for Stage 2 AWST sessions."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.stage_stage2_sandboxes import copy_toolbox
from src.interventions.patch_applier import verify_exact_reversion
from src.weight_io.safetensors_reader import (
    DEFAULT_FROZEN_PREFIXES,
    _resolve_tensor_file,
    inspect_checkpoint_inventory,
    sha256_file,
)

PAIR_SPECS: dict[str, dict[str, Any]] = {
    "9b_to_08b": {
        "donor_dir": ROOT / "hf_cache" / "models" / "qwen3.5_9b",
        "recipient_dir": ROOT / "hf_cache" / "models" / "qwen3.5_0.8b",
        "recipient_params": 873_438_784,
        "frozen_vision_tensors": 153,
        "pristine_shard_sha256": "04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696",
    },
    "9b_to_2b": {
        "donor_dir": ROOT / "hf_cache" / "models" / "qwen3.5_9b",
        "recipient_dir": ROOT / "hf_cache" / "models" / "qwen3.5_2b",
        "recipient_params": 2_274_069_824,
        "frozen_vision_tensors": 297,
        "pristine_shard_sha256": "aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1",
    },
}

MAX_DONOR_BUNDLE_BYTES = 200_000_000


def _load_module_from_path(module_name: str, script_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(script_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load module from {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _read_donor_tensors(donor_dir: Path, tensor_names: list[str]) -> tuple[dict[str, torch.Tensor], int]:
    tensors: dict[str, torch.Tensor] = {}
    total_bytes = 0
    for name in sorted(dict.fromkeys(tensor_names)):
        shard = _resolve_tensor_file(donor_dir, name)
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            t = f.get_tensor(name).contiguous()
        total_bytes += int(t.numel() * t.element_size())
        tensors[name] = t
    return tensors, total_bytes


def _permute_donor_tensors(tensors: dict[str, torch.Tensor], seed: int = 42) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    out: dict[str, torch.Tensor] = {}
    for name, t in tensors.items():
        if t.ndim >= 2:
            perm = torch.randperm(t.shape[0], generator=g)
            out[name] = t[perm].contiguous()
        elif t.ndim == 1 and t.numel() > 1:
            perm = torch.randperm(t.shape[0], generator=g)
            out[name] = t[perm].contiguous()
        else:
            out[name] = (-t).contiguous()
    return out


def _single_shard_sha256(ckpt_dir: Path) -> str:
    shards = sorted(ckpt_dir.glob("*.safetensors"))
    if len(shards) != 1:
        raise RuntimeError(f"Expected 1 safetensors shard in {ckpt_dir}, found {len(shards)}")
    return sha256_file(shards[0])


def audit_transcript_isolation(transcript_path: Path, allowed_sandbox: str) -> dict[str, Any]:
    """Check an Antigravity subagent transcript JSONL for out-of-sandbox paths."""
    allowed_variants = {
        allowed_sandbox,
        allowed_sandbox.replace("/private/tmp/", "/tmp/"),
        allowed_sandbox.replace("/tmp/", "/private/tmp/"),
    }
    forbidden_markers = (
        "awst_isolated_eval",
        "data/validation",
        "results/d015_",
        "results/m3_",
        "results/stage2_baseline_gap",
        "results/stage2_cuda_parity",
        "docs/progress.md",
        "docs/decisions.md",
        "runs/codex_",
        "runs/neon_",
        "runs/stage2_baselines",
    )
    violations: list[dict[str, Any]] = []
    total_lines = 0
    with transcript_path.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            total_lines += 1
            if lineno == 1:
                # Skip initial user prompt line (which states forbidden rules)
                continue
            for marker in forbidden_markers:
                if marker in line:
                    violations.append({"line": lineno, "marker": marker})
    return {
        "transcript_path": str(transcript_path),
        "allowed_sandbox": sorted(allowed_variants),
        "lines_audited": total_lines,
        "violations": violations,
        "passed": len(violations) == 0,
    }


def verify_arm(
    *,
    session_id: str,
    pair: str,
    arm: str,
    run_dir: Path,
    script_name: str,
    func_name: str,
    manifest_name: str,
    is_donor_free: bool = False,
    bundle_root: Path | None = None,
) -> dict[str, Any]:
    """Independently replay, verify invariants/reversion, and extract compact donor bundle."""
    spec = PAIR_SPECS[pair]
    donor_dir: Path = spec["donor_dir"]
    recipient_dir: Path = spec["recipient_dir"]

    script_path = run_dir / script_name
    archived_manifest_path = run_dir / manifest_name
    archived_manifest = json.loads(archived_manifest_path.read_text(encoding="utf-8"))

    # Locate archived shard sha256 if recorded
    archived_sha = archived_manifest.get("edited_sha256") or archived_manifest.get("shard_sha256")
    if not archived_sha and isinstance(archived_manifest.get("shards"), list) and archived_manifest["shards"]:
        archived_sha = archived_manifest["shards"][0].get("sha256")

    donor_tensors_used: list[str] = []
    if not is_donor_free:
        prov = archived_manifest.get("provenance", {})
        donor_tensors_used = list(
            prov.get("donor_tensors_used")
            or prov.get("donor_tensors")
            or archived_manifest.get("donor_tensors_used")
            or []
        )
        if not donor_tensors_used:
            raise ValueError(f"{manifest_name} missing provenance.donor_tensors_used")

    with tempfile.TemporaryDirectory(prefix=f"awst_verify_{session_id}_{arm}_") as td:
        tmp = Path(td)
        # Stage clean self-contained toolbox + script copy so `import toolbox` resolves cleanly
        work_dir = tmp / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        copy_toolbox(work_dir / "toolbox")
        # Copy all files from run_dir into work_dir/outputs so relative auxiliary files (.npz/.json) resolve
        out_scripts = work_dir / "outputs"
        shutil.copytree(run_dir, out_scripts)

        old_sys_path = list(sys.path)
        sys.path.insert(0, str(work_dir))
        try:
            mod = _load_module_from_path(f"verify_{session_id}_{arm}", out_scripts / script_name)
            fn = getattr(mod, func_name)

            # 1. Two independent deterministic replays
            replay1_dir = tmp / "replay1"
            replay2_dir = tmp / "replay2"
            m1_path = tmp / "m1.json"
            m2_path = tmp / "m2.json"

            if is_donor_free:
                m1 = fn(str(recipient_dir), str(replay1_dir), str(m1_path))
                m2 = fn(str(recipient_dir), str(replay2_dir), str(m2_path))
            else:
                m1 = fn(str(donor_dir), str(recipient_dir), str(replay1_dir), str(m1_path))
                m2 = fn(str(donor_dir), str(recipient_dir), str(replay2_dir), str(m2_path))

            sha1 = _single_shard_sha256(replay1_dir)
            sha2 = _single_shard_sha256(replay2_dir)
            assert sha1 == sha2, f"Non-deterministic replay: {sha1} != {sha2}"
            if archived_sha:
                assert sha1 == archived_sha, f"Replay SHA mismatch vs archived manifest: {sha1} != {archived_sha}"

            # 2. Structural invariants & frozen vision verification
            inv = inspect_checkpoint_inventory(replay1_dir)
            assert inv["total_params"] == spec["recipient_params"], (
                f"Param count mismatch: {inv['total_params']} != {spec['recipient_params']}"
            )
            assert inv["frozen_tensor_count"] == spec["frozen_vision_tensors"], (
                f"Frozen vision count mismatch: {inv['frozen_tensor_count']} != {spec['frozen_vision_tensors']}"
            )
            # Bit-exact frozen vision check against pristine recipient
            pristine_shard = sorted(recipient_dir.glob("*.safetensors"))[0]
            edited_shard = sorted(replay1_dir.glob("*.safetensors"))[0]
            vision_checked = 0
            with safe_open(str(pristine_shard), framework="pt", device="cpu") as fp, safe_open(
                str(edited_shard), framework="pt", device="cpu"
            ) as fe:
                for k in fp.keys():
                    if k.startswith(DEFAULT_FROZEN_PREFIXES):
                        assert torch.equal(fp.get_tensor(k), fe.get_tensor(k)), f"Frozen vision tensor mutated: {k}"
                        vision_checked += 1
            assert vision_checked == spec["frozen_vision_tensors"]

            # 3. Exact float64 reversion check
            rev_dir = tmp / "reverted"
            rev_info = verify_exact_reversion(
                base_dir=recipient_dir,
                edited_dir=replay1_dir,
                reverted_dir=rev_dir,
            )
            rev_sha = _single_shard_sha256(rev_dir)
            assert rev_sha == spec["pristine_shard_sha256"], (
                f"Reverted SHA mismatch: {rev_sha} != {spec['pristine_shard_sha256']}"
            )

            result: dict[str, Any] = {
                "session_id": session_id,
                "pair": pair,
                "arm": arm,
                "script": str(script_path.resolve().relative_to(ROOT)),
                "script_sha256": sha256_file(script_path),
                "replay_sha256": sha1,
                "matches_archived_sha256": (archived_sha == sha1) if archived_sha else None,
                "deterministic_2x": True,
                "total_params": inv["total_params"],
                "frozen_vision_tensors_verified": vision_checked,
                "changed_params": m1.get("changed_params") if isinstance(m1, dict) else archived_manifest.get("changed_params"),
                "overall_relative_frobenius_norm": (
                    m1.get("overall_relative_frobenius_norm")
                    if isinstance(m1, dict)
                    else archived_manifest.get("overall_relative_frobenius_norm")
                ),
                "reversion_verified": True,
                "reversion_info": rev_info,
                "reverted_sha256": rev_sha,
            }

            if not is_donor_free:
                # 4. Extract compact <200 MB donor bundle & verify sentinel donor_override + CLI --donor-override-dir + C5 permutation
                donor_tensors, raw_bytes = _read_donor_tensors(donor_dir, donor_tensors_used)
                assert raw_bytes <= MAX_DONOR_BUNDLE_BYTES, (
                    f"Donor bundle exceeds 200 MB limit: {raw_bytes} > {MAX_DONOR_BUNDLE_BYTES}"
                )

                bundle_dir = (
                    (bundle_root / f"{session_id}_{arm}")
                    if bundle_root is not None
                    else (tmp / "bundle")
                )
                bundle_dir.mkdir(parents=True, exist_ok=True)
                bundle_file = bundle_dir / "donor_bundle.safetensors"
                save_file(donor_tensors, str(bundle_file))

                sentinel_donor = tmp / "DO_NOT_TOUCH_INACCESSIBLE_DONOR"

                # 4a. Python dict donor_override
                ov_dict_dir = tmp / "ov_dict"
                fn(
                    str(sentinel_donor),
                    str(recipient_dir),
                    str(ov_dict_dir),
                    str(tmp / "m_ov_dict.json"),
                    donor_override=donor_tensors,
                )
                sha_ov_dict = _single_shard_sha256(ov_dict_dir)
                assert sha_ov_dict == sha1, f"donor_override dict SHA mismatch: {sha_ov_dict} != {sha1}"

                # 4b. Python donor_override_dir
                ov_dir_out = tmp / "ov_dir"
                fn(
                    str(sentinel_donor),
                    str(recipient_dir),
                    str(ov_dir_out),
                    str(tmp / "m_ov_dir.json"),
                    donor_override_dir=str(bundle_dir),
                )
                sha_ov_dir = _single_shard_sha256(ov_dir_out)
                assert sha_ov_dir == sha1, f"donor_override_dir SHA mismatch: {sha_ov_dir} != {sha1}"

                # 4c. CLI --donor-override-dir in isolated subprocess
                ov_cli_out = tmp / "ov_cli"
                cmd = [
                    sys.executable,
                    str(out_scripts / script_name),
                    "--donor-dir",
                    str(sentinel_donor),
                    "--recipient-dir",
                    str(recipient_dir),
                    "--out-dir",
                    str(ov_cli_out),
                    "--manifest-out",
                    str(tmp / "m_ov_cli.json"),
                    "--donor-override-dir",
                    str(bundle_dir),
                ]
                proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"CLI --donor-override-dir failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
                sha_ov_cli = _single_shard_sha256(ov_cli_out)
                assert sha_ov_cli == sha1, f"CLI --donor-override-dir SHA mismatch: {sha_ov_cli} != {sha1}"

                # 4d. Seed-42 permuted C5 donor_override check
                perm_tensors = _permute_donor_tensors(donor_tensors, seed=42)
                c5_out = tmp / "c5_seed42"
                c5_m_path = tmp / "m_c5.json"
                c5_m = fn(
                    str(sentinel_donor),
                    str(recipient_dir),
                    str(c5_out),
                    str(c5_m_path),
                    donor_override=perm_tensors,
                )
                sha_c5 = _single_shard_sha256(c5_out)
                assert sha_c5 != sha1, "Permuted C5 donor_override produced identical checkpoint!"
                verify_exact_reversion(
                    base_dir=recipient_dir,
                    edited_dir=c5_out,
                    reverted_dir=tmp / "c5_rev",
                )
                assert _single_shard_sha256(tmp / "c5_rev") == spec["pristine_shard_sha256"]

                result.update(
                    {
                        "donor_tensors_used": sorted(donor_tensors.keys()),
                        "donor_bundle_bytes": raw_bytes,
                        "donor_bundle_mb": round(raw_bytes / 1_000_000, 3),
                        "donor_bundle_path": str(bundle_file) if bundle_root is not None else None,
                        "donor_bundle_sha256": sha256_file(bundle_file),
                        "sentinel_donor_override_dict_exact": True,
                        "sentinel_donor_override_dir_exact": True,
                        "sentinel_cli_donor_override_dir_exact": True,
                        "c5_seed42_distinct_sha256": sha_c5,
                        "c5_seed42_rel_frob": c5_m.get("overall_relative_frobenius_norm") if isinstance(c5_m, dict) else None,
                        "c5_seed42_reversion_verified": True,
                    }
                )
            return result
        finally:
            sys.path[:] = old_sys_path
            for _k in [k for k in list(sys.modules) if k == "toolbox" or k.startswith("toolbox.")]:
                sys.modules.pop(_k, None)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify a Stage 2 AWST session and extract portable donor bundle.")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--pair", required=True, choices=list(PAIR_SPECS.keys()))
    parser.add_argument("--track", required=True, choices=["T1", "T2"])
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--include-c1", action="store_true")
    parser.add_argument("--bundle-root", type=Path, default=ROOT / "hf_cache" / "stage2_bundles")
    parser.add_argument("--transcript-jsonl", type=Path, default=None)
    parser.add_argument("--allowed-sandbox", type=str, default=None)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    script_name = "apply_t2.py" if args.track == "T2" else "apply_t1.py"
    func_name = "apply_t2" if args.track == "T2" else "apply_t1"

    summary: dict[str, Any] = {
        "session_id": args.session_id,
        "pair": args.pair,
        "track": args.track,
        "run_dir": str(args.run_dir),
        "arms": {},
    }
    summary["arms"][args.track] = verify_arm(
        session_id=args.session_id,
        pair=args.pair,
        arm=args.track,
        run_dir=args.run_dir,
        script_name=script_name,
        func_name=func_name,
        manifest_name="patch_manifest.json",
        is_donor_free=False,
        bundle_root=args.bundle_root,
    )
    if args.include_c1:
        summary["arms"]["C1"] = verify_arm(
            session_id=args.session_id,
            pair=args.pair,
            arm="C1",
            run_dir=args.run_dir,
            script_name="apply_c1.py",
            func_name="apply_c1",
            manifest_name="c1_patch_manifest.json",
            is_donor_free=True,
            bundle_root=None,
        )
    if args.transcript_jsonl is not None:
        if not args.allowed_sandbox:
            raise ValueError("--allowed-sandbox is required with --transcript-jsonl")
        summary["transcript_audit"] = audit_transcript_isolation(args.transcript_jsonl, args.allowed_sandbox)
        assert summary["transcript_audit"]["passed"], f"Transcript isolation FAILED: {summary['transcript_audit']}"

    summary["all_checks_passed"] = True
    text = json.dumps(summary, indent=2)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
