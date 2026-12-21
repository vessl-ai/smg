"""Compare dependencies in base/src and merge/src from the CI workspace."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path


def scan(root):
    # Trivy reads pinned requirements but not standalone pyproject.toml files.
    for path in (root / "src").rglob("pyproject.toml"):
        if path.is_symlink():
            continue
        data = tomllib.loads(path.read_text())
        project = data.get("project", {})
        deps = data.get("build-system", {}).get("requires", []) + project.get("dependencies", [])
        for group in project.get("optional-dependencies", {}).values():
            deps.extend(group)
        pins = [dep for dep in deps if "==" in dep.split(";")[0]]
        if pins:
            output = root / "pins" / path.relative_to(root / "src") / "requirements.txt"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text("\n".join(pins) + "\n")

    report = subprocess.check_output(
        [
            "trivy",
            "fs",
            "--scanners",
            "vuln",
            "--severity",
            "HIGH,CRITICAL",
            "--skip-db-update",
            "--offline-scan",
            "--ignorefile=",
            "--list-all-pkgs",
            "--skip-files",
            "src/clients/java/pom.xml",
            "--skip-files",
            "src/scripts/bench/multimodal/requirements.txt",
            "--format",
            "json",
            str(root),
        ]
    )
    results = json.loads(report)["Results"]
    if not any(row.get("Packages") for row in results):
        sys.exit(f"No dependencies scanned in {root}")
    findings = {}
    for row in results:
        for vuln in row.get("Vulnerabilities", []):
            if vuln.get("FixedVersion"):
                key = (row["Target"], vuln["PkgName"], vuln["VulnerabilityID"])
                findings[key] = vuln
    print(f"{root}: {len(findings)} fixable High/Critical findings")
    return findings


def main():
    subprocess.run(["trivy", "fs", "--download-db-only"], check=True)
    base = scan(Path("base"))
    merge = scan(Path("merge"))
    added = sorted(merge.keys() - base.keys())
    for target, package, advisory in added:
        v = merge[target, package, advisory]
        print(
            f"{target!r} {v['Severity']} {advisory} {package} {v['InstalledVersion']} -> {v['FixedVersion']}"
        )
    if added:
        sys.exit(f"Found {len(added)} new fixable High/Critical vulnerabilities")


if __name__ == "__main__":
    main()
