"""TraceX Admin Configuration.

Update ADMIN_USERNAME and ADMIN_PASSWORD below (or set the environment variables
TRACEX_ADMIN_USERNAME and TRACEX_ADMIN_PASSWORD) to change the Admin Panel login
credentials. Restart the backend server after editing this file.
"""

import os

ADMIN_USERNAME = os.getenv("TRACEX_ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("TRACEX_ADMIN_PASSWORD", "admin")
TOKEN_TTL_SECONDS = 60 * 60 * 24
