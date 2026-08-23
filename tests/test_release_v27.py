#!/usr/bin/env python3
"""v2.7 release contract.

The release version lives in three places that have to agree. The installer
compares its own RELEASE_VERSION against the label baked into the final image
and skips the Step 4 rebuild when they match, so a bump that misses one of
them either rebuilds an already-current image on every run or accepts a stale
one that predates the patch changes.
"""

import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE = "2.7"


class ReleaseVersionTests(unittest.TestCase):
    def test_installer_declares_the_release(self):
        installer = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
        self.assertIn(f'RELEASE_VERSION="{RELEASE}"', installer)

    def test_images_carry_the_same_version_label(self):
        for name in ("Dockerfile.v2", "Dockerfile.v2-tq"):
            with self.subTest(dockerfile=name):
                dockerfile = (REPO_ROOT / "docker" / name).read_text(encoding="utf-8")
                self.assertIn(
                    f'LABEL org.opencontainers.image.version="{RELEASE}"', dockerfile
                )

    def test_readme_documents_the_release(self):
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(f"### v{RELEASE} release", readme)


if __name__ == "__main__":
    unittest.main()
