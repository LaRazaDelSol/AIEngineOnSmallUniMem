# Qwen4 Dashboard Model Controls

## Overview
Manage Qwen4 directly from the PS5 Dashboard.

Features:
- Start, Stop and Restart model.
- Resident and Hybrid mode selection.
- Live model status monitoring.
- Active request cancellation.
- Dashboard remains available when the model is stopped.

## Supported Modes

| Mode | Pack |
|---|---|
| Resident | qwen4_265 |
| Hybrid | qwen4_317 |

## Dashboard
URL: http://PS5-IP:8080

Model controls are available in the Monitor section.

## Installation

Install the systemd service:

    sudo systemctl disable --now ps5lm-dash.service
    sudo install -m 0644 runtime-qwen4/systemd/qwen4-dashboard.service /etc/systemd/system/qwen4-dashboard.service
    sudo systemctl daemon-reload
    sudo systemctl enable --now qwen4-dashboard.service

## Service Management

Check status:

    sudo systemctl status qwen4-dashboard.service

Restart Dashboard:

    sudo systemctl restart qwen4-dashboard.service

View logs:

    sudo journalctl -u qwen4-dashboard.service -f

## Troubleshooting

Check port 8080:

    sudo ss -lntp | grep ':8080'

Check Dashboard logs:

    sudo journalctl -u qwen4-dashboard.service -n 100 --no-pager

Check inference health:

    curl http://127.0.0.1:8081/health

The inference API being offline while the model is stopped is expected.

## Important

- Only one Dashboard instance should listen on port 8080.
- Resident and Hybrid engines must not run simultaneously.
- Use the Dashboard controls for normal model lifecycle operations.
- Keep model assets and generated build files outside Git commits.
