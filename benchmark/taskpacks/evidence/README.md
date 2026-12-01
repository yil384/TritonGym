# Admission evidence

Reviewed reports that back a true status in `../admission.json` are committed
here (for example `performance-gpu-reference-<commit>.json`). `reports/` is
gitignored and absent on a clean CI checkout, so the inventory validator
rejects pointers into it. An `https://` URL to a CI run or artifact is also
accepted. Never edit a committed report; add a new file for a new run.
