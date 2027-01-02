# Connecting Swara to Modal

## Normal use on the development laptop

1. In the Modal dashboard select the same workspace as Swara. Under Usage & Billing confirm the **Spend limit** is $0 and check remaining included compute. The usage limit includes credits and is a different number. Modal warns that volume storage can still accrue.
2. In the original release checkout, run `.\project-modal.cmd` when you want to host a test call. The Windows launcher uses the project Python and its pinned Modal SDK. It checks the login and prints a sign-in link if needed. Only approve the expected workspace. The launcher requests a 12-hour token.
3. Check the printed workspace name before typing `START`. This starts a temporary app and uses compute credits. The startup confirmation also covers uploading the private model pack. For a connection check without a GPU, use the commands below instead.
4. Stop the temporary call with Ctrl+C. Check the Modal dashboard to confirm the temporary app has stopped. This leaves a separately deployed phone backend alone.

## Check access without starting a GPU

Open PowerShell in the release checkout. These commands assume Swara's environment has already been installed.

```powershell
$env:PYTHONPATH = ".asr-panel/modal-client"
.venv/Scripts/python.exe -m modal profile current
.venv/Scripts/python.exe -m modal app list
```

The profile identifies the local selection. A successful app listing verifies access. If authentication expired, run the following and repeat the check. To choose the sign-in browser yourself, set the browser variable only for this command.

```powershell
$previousBrowser = $env:BROWSER
try {
    $env:BROWSER = 'unused-browser %s'
    .venv/Scripts/python.exe -m modal token new --expires-in 12h
} finally {
    $env:BROWSER = $previousBrowser
}
```

Keep credentials on the machine. Never paste tokens into chats or commit them. Switching ChatGPT workspaces does not renew this separate [Modal login](https://modal.com/docs/cli/latest/token).

## Optional coding tools

- A [Modal skill](https://modal.com/docs/guide/getting-started) provides coding guidance and SDK documentation. From the desired project folder, with the Python path above, run `.venv/Scripts/python.exe -m modal skills install` to add it under `.agents/skills/modal`. Each Git worktree has its own local files. Review generated files before sharing them. The skill does not grant account access.
- [Modal MCP](https://modal.com/docs/guide/mcp) is an optional agent service in alpha. It supports documentation lookup and running code in Modal sandboxes, which can use credits and modify resources. Add it only if you want that separate access. In [Codex MCP settings](https://developers.openai.com/codex/mcp) add a Streamable HTTP server called `modal` at `https://mcp.modal.com/mcp`. Sign in using OAuth and choose the minimum workspace and environment access. Test with the read-only `modal_environment_info` tool. The local Swara runtime still uses its SDK credentials.
- If browser control fails, try a fresh desktop chat in the same workspace and ask `@Browser open https://modal.com/ and report the page title only`. Check [Settings → Browser → Agent permissions](https://learn.chatgpt.com/docs/browser) for site restrictions. If the browser is unavailable before opening any site, test another workspace if available. A locked setting may require the workspace owner. Avoid clearing browser data or reinstalling Swara as a first step.
