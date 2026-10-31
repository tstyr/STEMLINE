"""Publish this project's reviewed source to the authorized tstyr/STEMLINE private repo.

Uses existing Git Credential Manager authentication in memory. Never prints/stores the token.
No force push, visibility changes, uploaded audio, model weights or local settings.
"""
import argparse
import json
import os
import re
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OWNER, REPOSITORY = "tstyr", "STEMLINE"
ENV = {**os.environ, "GIT_TERMINAL_PROMPT":"0", "GCM_INTERACTIVE":"Never"}


def git(*arguments, capture=True):
    return subprocess.run(["git", *arguments], cwd=ROOT, env=ENV, check=True,
                          text=True, capture_output=capture).stdout


def publish(message):
    credentials = subprocess.run(["git", "credential", "fill"], cwd=ROOT, env=ENV, check=True,
        input=f"protocol=https\nhost=github.com\nusername={OWNER}\n\n",text=True,capture_output=True)
    values = dict(line.split("=",1) for line in credentials.stdout.splitlines() if "=" in line)
    token = values.get("password", "")
    def request(method,path,data=None):
        req = urllib.request.Request("https://api.github.com"+path, method=method,
            data=None if data is None else json.dumps(data).encode(), headers={
                "Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=30) as response:
            return json.load(response)
    profile = request("GET","/user")
    if profile["login"] != OWNER:
        raise RuntimeError("The Git account does not match the authorized owner")
    if not (ROOT/".git").exists():
        git("init","-b","main")
    git("config","user.name",OWNER)
    git("config","user.email",f"{profile['id']}+{OWNER}@users.noreply.github.com")
    git("config","credential.username",OWNER)
    paths = [".gitignore",".dockerignore",".python-version","pyproject.toml","uv.lock","README.md",
             "server","web","cloud","evaluation","scripts","docs","tests",".github"]
    git("add","--",*paths)
    staged = git("diff","--cached","--name-only","-z").split("\0")
    for name in filter(None,staged):
        path = Path(name)
        if any(part in {".data",".env",".venv",".engine","private","__pycache__","output"} for part in path.parts) or path.suffix.lower() in {".wav",".mp3",".mid",".flac",".safetensors",".gguf",".pt",".pth",".pyc"}:
            raise RuntimeError("Private/runtime file staged: "+name)
        data = (ROOT/path).read_text(encoding="utf-8")
        if re.search(r"(?:hf_|ghp_|github_pat_)[A-Za-z0-9_]{20,}",data):
            raise RuntimeError("Possible credential found in source: "+name)
    if any(staged):
        git("commit","-m",message)
    try:
        repository = request("GET",f"/repos/{OWNER}/{REPOSITORY}")
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise RuntimeError(f"GitHub repository lookup failed: HTTP {error.code}") from None
        repository = request("POST","/user/repos",{"name":REPOSITORY,"private":True,
            "description":"Private audio-to-MIDI, notation and synchronized lyrics workbench"})
    if not repository["private"] or repository["owner"]["login"] != OWNER:
        raise RuntimeError("The destination must remain private and owned by tstyr")
    url = f"https://github.com/{OWNER}/{REPOSITORY}.git"
    remotes = git("remote").splitlines()
    if "origin" not in remotes:
        git("remote","add","origin",url)
    elif git("remote","get-url","origin").strip() != url:
        raise RuntimeError("Existing origin differs from the authorized destination")
    git("push","-u","origin","main")
    local = git("rev-parse","HEAD").strip()
    remote = git("ls-remote","origin","refs/heads/main").split()[0]
    if local != remote:
        raise RuntimeError("Remote branch did not match the local commit")
    print(json.dumps({"repository":repository["html_url"],"private":True,"commit":local,"remote_verified":True}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--message",default="Add STEMLINE studio, notation, tempo, lyrics and GPU workflows")
    args = parser.parse_args()
    try:
        publish(args.message)
    except urllib.error.HTTPError as error:
        raise SystemExit(f"GitHub API failed: HTTP {error.code}; no credential was written to output")
