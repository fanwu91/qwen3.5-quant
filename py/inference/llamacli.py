import subprocess
import os

def buildcmd(llama_cli_path, model_path, mmproj_path, img_path, prompt_text, sampling_params):
    return [
        "llama-cli",
        "-m", model_path,
        "--mmproj", mmproj_path,
        "--image", img_path,
        "-p", prompt_text,
        "-ngl", "999",
        "-c", "4096",
        "-b", "128",
        "-n", str(sampling_params["max_tokens"]),
        "--temp", str(sampling_params["temperature"]),
        "--top-p", str(sampling_params["top_p"]),
        "--top-k", str(sampling_params["top_k"]),
        "--presence-penalty", str(sampling_params["presence_penalty"]),
        "--reasoning", "off",
        "--no-display-prompt",
        "--single-turn",
        "--simple-io"
    ]

def run(cmd):
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=os.environ.copy(),
        text=True,
        timeout=120
    )
