import argparse
import sys
from pathlib import Path

from .scanner import scan_vault
from .report import write_outputs


def build_parser():
    parser = argparse.ArgumentParser(
        prog="obsidian-vault-scanner",
        description="Read-only inventory scanner for an Obsidian Markdown vault."
    )
    parser.add_argument(
        "--vault", required=True,
        help='Path to the Obsidian vault, e.g. "C:\\Users\\You\\Documents\\MyVault"'
    )
    parser.add_argument(
        "--output",
        help="Output directory outside the vault. Defaults to a sibling folder named <VaultName>_analysis."
    )
    return parser


def main():
    args = build_parser().parse_args()
    vault = Path(args.vault).expanduser().resolve()

    if not vault.exists() or not vault.is_dir():
        print(f"ERROR: Vault directory does not exist: {vault}", file=sys.stderr)
        return 2

    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else vault.parent / f"{vault.name}_analysis"
    )

    try:
        result = scan_vault(vault)
        write_outputs(result, output, vault)
    except Exception as exc:
        print(f"ERROR: Scan failed: {exc}", file=sys.stderr)
        return 1

    print("\nScan completed.")
    print(f"Vault:   {vault}")
    print(f"Notes:   {len(result['notes'])}")
    print(f"Output:  {output}")
    print("\nGenerated:")
    for name in ("vault_analysis_report.md", "inventory.json", "notes.csv", "links.csv", "scan_summary.json"):
        print(f"  - {output / name}")
    return 0
