"""Create the runner's secret truth salt once (run on the Colab VM, never locally). Prints no part of it."""

import secrets

from lensenv.truth import SALT_FILE

if SALT_FILE.exists():
    print(f"{SALT_FILE} already exists; keeping it")
else:
    SALT_FILE.write_text(secrets.token_hex(32))
    SALT_FILE.chmod(0o600)
    print(f"wrote a new salt to {SALT_FILE}")
