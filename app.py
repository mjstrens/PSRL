import os
import socket
import sys

SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000


def _port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        return probe.connect_ex((host, port)) != 0


if __name__ == "__main__":
    print("Loading PSRL app (imports can take about 10 seconds)...", flush=True)
    from ui.layout import INFO_CSS, INFO_JS, demo

    if not _port_is_free(SERVER_HOST, SERVER_PORT):
        sys.exit(
            f"Cannot start: port {SERVER_PORT} on {SERVER_HOST} is already in use, "
            "probably by another running copy of this app. Stop that process "
            f"or change SERVER_PORT in {os.path.basename(__file__)}."
        )
    print(f"Starting server at http://{SERVER_HOST}:{SERVER_PORT}", flush=True)
    demo.launch(
        css=INFO_CSS,
        js=INFO_JS,
        server_name=SERVER_HOST,
        server_port=SERVER_PORT,
        share=False,
        inbrowser=True,
    )


# $cfPaths = @(
#     "$env:ProgramFiles\cloudflared\cloudflared.exe",
#     "${env:ProgramFiles(x86)}\cloudflared\cloudflared.exe",
#     "$env:LOCALAPPDATA\Microsoft\WinGet\Packages\Cloudflare.cloudflared*\cloudflared.exe"
# )
# $cf = Get-ChildItem -Path $cfPaths -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName

# if ($cf) {
#     Write-Host "Found at: $cf"
#     & $cf tunnel --url http://127.0.0.1:8000
# } else {
#     Write-Host "Not found in standard winget paths."
# }
