# ExMekh Agent — Local AI Studio Frontend for ExMekh-Lib

A Python frontend inspired by modern local LLM interfaces such as **LM Studio**, **Unsloth**, and **BionicGPT**. It is designed to integrate directly with the hierarchical agentic framework `exmekh_lib` and its distributed wheel package.

---

## Key Features

- **Dark Theme Inspired by LM Studio & Unsloth**: High-contrast obsidian/charcoal palette with support for markdown syntax, code blocks, and modern aesthetics.
- **Real-Time Streaming**:
  - **Collapsible Thinking Block**: visualization of reasoning tokens with an expandable animated view, identical to DeepSeek-R1 / LM Studio.
  - **Tool & Skill Execution Cards**: monitoring of hierarchical tools invoked by `DeepAgent` with depth tracking and skill paths.
  - **Turn Steering**: send a queued message as guidance to the active DeepAgent run. Accepted guidance and its delivery position remain visible after a page refresh and in saved conversation history. Guidance delivered inside a skill retains its canonical output ID in `get_execution_history` and `read_tool_output` across later turns, including its attached images and rendered PDF pages.
- **Generated images**: each `generate-image` invocation has animated placeholders matching the requested count and aspect ratio. Original PNGs replace those placeholders at the tool's position in the chat. Images remain visible when their skill is collapsed and survive saved-chat reloads. The gallery supports previous/next images, arrow keys, download, copying PNG pixels, and Escape to close against a blurred backdrop. Background generations keep the turn open until their image feedback arrives, and cancellation stops that wait.
  Skeletons show only percentage and elapsed time, without a phase label or
  progress bar. Unknown percentages show `—%`.
  Native SSE progress and heartbeats share a contract across CPU, Metal, CUDA
  and future image models. The optional `image_timeout_seconds` controls the
  total image deadline separately from connection inactivity; the Metal example
  selects 1200 seconds. See the [progress contract](../docs/architecture/native-image-progress.md).
  Global Settings → **Send generated images to the agent** controls the library's `include_image_in_result` parameter (enabled by default). Disabling it preserves the original images in the UI while omitting model attachments. `INCLUDE_GENERATED_IMAGES_IN_CONTEXT` persists the setting.

- **Images and PDFs**:
  - Pick, drop, or paste several images in one message, including queued guidance.
  - Click thumbnails in the composer or saved chat for a large preview with a blurred backdrop; close it with the button or Escape.
  - PDFs render locally into images: at most the first **10 pages per document**, in page order. The composer shows the selected/total page count and warns when pages are omitted.
  - Images keep their orientation and are resized to at most **2048 pixels per side**. Animated images use their first frame.
  - Original files stay in scoped temporary storage. Saved previews and their destinations survive reloads. Each raster image can target the LLM, the image model, or both. A new upload defaults to the LLM, and attaching a generated result defaults to the image model.
  - Chat Completions and Responses both use ExMekh-Lib mixed user inputs. The endpoint/model must support vision; DS4 needs its matching encoder loaded with `--vision`.

- **Editable messages**: change text, remove or add attachments, and select new image destinations before regenerating a response. Cancel keeps the original message and attachments. Saving discards subsequent conversation history and restarts the turn. Editing a queued message restores its attachments and their destinations to the composer.
- **Agent profiles and visual customization**:
  - Choose Generic, Programmer, Creative, or Custom through four icon buttons in Project settings. The Custom icon opens the visual editor; tooltips and accessible names explain each profile. Chat agent settings override the project profile only for that conversation; new chats inherit the project default.
  - Customize a profile on a draggable canvas. Purple connections represent HDS sub-agents, while blue and green connections assign skills and tools to an HDS or skill. Dashed connections show skill dependencies, including nested skills and shared tools. Select cards to connect, disconnect, remove, choose the root, or configure sub-agent history. Connect to lists only valid new connections. Lines follow nodes during dragging; arrow controls pan smoothly in small steps. Undo or Ctrl+Z / Cmd+Z restores every board edit while text fields keep their native undo.
  - The palette includes bundled resources and capabilities discovered in the configured project paths. Create HDS instructions or edit a capability as a named copy; library originals remain available. Skill and HDS editors separate the description from the instructions and hide the YAML front matter. Sub-skills and sub-tools are read-only in the editor and generated from the canvas connections when saving and running the agent. Copies live under `data/agent-capabilities/`, and generated runtime configurations under `data/agent-designs/`.
  - Deep Thinking retains provider thinking in direct tool output headers, up to 200 tokens before summarizing. A renamed copy follows ordinary skill behavior; the editor explains this distinction.
- **Tool approvals**: a pulsing grey shield marks an approval in progress; it turns green when approved and red when denied. The decision belongs to the tool invocation, including tools inside skills and child agents, and remains visible in saved chats.

- **Readable execution results**: tool rows remain compact until clicked or activated with Enter/Space. Expanded results scroll within a bounded panel; completed skills offer their result in the last row of the expanded skill. Raw History preserves the XML header at the top of content with readable indentation while copying the original JSON. Archived read_tool_output results are matched by output ID and summary mode, including older saved chats.
- **Responsive tabs**: chat, execution graph, history, dialogs, and the agent editor adapt to desktop, tablet, and phone widths.
- **Conversation recall**. Call `get_execution_history(query="migration", limit=5)`
  to find earlier user messages, assistant replies and tool names or IDs on the
  current branch, including turns restored from a compacted chat. Search is
  literal and case-insensitive. Each match includes the turn, role and up to
  240 characters. Bash previews include the first 120 command characters.
  Pass the returned `next-position` as `start_position` to continue.
  Each agent searches its own conversation. System instructions, reasoning,
  attachments and tool output bodies stay outside search. Use
  `get_execution_history()` for the execution overview and `read_tool_output`
  for a specific result.
- **Automatic context compaction**: each DeepAgent node compacts its working history before the next inference at 80% of the server-reported context limit. Change the percentage (1–99) in Global Settings. Unknown server limits do not activate compaction. Graph and Raw retain original calls and outputs; a switch in Raw selects the complete execution archive or the current model context. Saved chats resume from the compact context while keeping their inspectable archive.
  During tool use the node may compact earlier to leave room for the response
  and twice the largest assistant tool call batch in the current turn. This
  reserve is capped at a quarter of the context. At the soft threshold, the
  latest complete batch stays together when older tool results can be compacted.
  Explicit compaction and the hard context limit can still reclaim it.
  A budgeted automatic replacement is applied only when the complete request
  becomes smaller and fits. Short outputs whose synthetic wrappers would grow
  the context remain unchanged. An oversized request that cannot be reduced
  enough is stopped with its originals retained. The bundled SDK patch and
  rebuild instructions are recorded in [vendor-patches](vendor-patches/README.md).
  The bundled coding agent can inspect, read, create, edit and delete workspace
  files directly. Editing requires inspection and reading in the same scope.

  With a known server limit, a request budget also protects against tool batches
  jumping across the threshold: compaction externalizes large outputs when needed,
  bounds its scoring and summary requests, and checks the result before inference.
  Protected input that still cannot fit stops the turn with an explicit error.
  A temporary progress bar appears inside the assistant response during compaction,
  showing completed/total outputs, elapsed time, and remaining time estimated from
  actual summaries. It survives page reconnection and disappears when compaction
  ends, fails, or is stopped. The library system configuration retains a target
  of 10% of candidates above the summary threshold, with a minimum of two when
  available and all ties at the cutoff preserved.
  Graph shows each applied compaction as a separate lime point at its execution
  boundary, with a legend entry and selectable event details. One operation
  replacing several history blocks produces one point; saved chats retain the
  events for root and child conversations. Legacy chats display available
  compaction markers without fabricated execution stages or timestamps.

- **Local Provider Control**:
  - Dynamic health check of the local server endpoint (LM Studio, Ollama, llama.cpp, vLLM).
  - Dynamic discovery and selection of installed models.
  - Project conversations automatically use **DeepAgent**; standalone **Quick Chats** use the library's `quick` HDS with web search, page reading, file inspection/reading and image generation. Shell commands, file writes and delegated agents are unavailable.
- **Projects and Quick Chats**:
  - Projects are named after their selected work folder. The folder is fixed after creation.
  - Project settings prioritize agent selection, then default bash approvals. The less frequently changed capabilities folders stay in a collapsed section. Sub-agent history is configured on the agent canvas.
  - The default capabilities folder is always included and read-only. Add extra folders with the native folder picker (select a `capabilities` folder or its containing project), remove them independently, and reuse them across project chats. Duplicate references are ignored; saved legacy single-folder overrides are retained as additional folders.
  - Bash approval changes inside a chat stay local; the project default applies to newly created conversations.
  - Persistent chat history lives under `data/chats/`, and project settings under `data/projects/`.
  - Temporary uploads and pasted files use `<work_root>/tmp/projects/<project_id>/`; Quick Chats use the frontend code folder and `tmp/quickchats/`.
  - Inline suggestions: while you type, the selected DS4 model proposes the next words in grey after your text, followed by a TAB badge. Tab (or a click on the badge) accepts them and Esc hides them. Words below the minimum confidence are discarded together with those after them. **Settings → Conversations** sets the switch, the minimum confidence, the maximum words, and the maximum predicted tokens (`INPUT_SUGGESTIONS_*` in `.env`). The model shows nothing while it generates, and drafts are never sent to servers that are not DS4.
  - Input drafts and uploads stay with their original conversation when switching chats. Unsent text is saved separately under `data/drafts/` and restored after closing a window or restarting the frontend; sending the message or clearing the input removes its saved text draft. Quick Chats keep attachments as scoped file references for their read tools and send images and rendered PDF pages as native vision inputs.
  - Deleting a project deletes its conversations and stops their active turns. The selected work folder remains available.
  - Existing agent conversations are automatically grouped by work folder. When their previous settings differ, the most recently updated chat supplies the shared project settings; each chat keeps its bash approval mode and approval history.
- **Automatic `exmekh_lib` Wheel Synchronization**:
  - WSL shell script to build the sibling ExMekh-Lib sources, update the frontend wheel and lockfile, and reinstall ExMekh-Lib.

---

## Wheel Synchronization from `exmekh_lib`

To rebuild the bundled wheel, prepare the pinned source revision and apply the
agent overlay described in [vendor-patches](vendor-patches/README.md).

From the repository root in WSL:

```sh
./agent/sync_exmekh_lib.sh
```

The script builds the current sources in the sibling `exmekh_lib/` directory, copies the
resulting wheel into `agent/wheels/`, updates its path in `pyproject.toml` and
`uv.lock`, and reinstalls ExMekh-Lib. After a successful sync, it removes older ExMekh-Lib wheels.
No previous build or frontend virtual environment is required. Wheel cleanup runs
only after a successful installation.

The installed sync command is `uv run sync-exmekh-lib` from `agent/`.
To start the framework's interactive CLI with the frontend's locked wheel:

```sh
cd agent
uv run --frozen --env-file .env exmekh-lib
```

The Python namespace is `exmekh_lib`; the distribution and console command are
`exmekh-lib`. The frontend integration module is `exmekh_agent.exmekh_bridge`. The CLI
loads `BASE_URL` and `API_KEY` from `.env` with the command above. Set `EXMEKH_LIB_MODEL`
and `EXMEKH_LIB_API` to override its model and API; these are the environment variable
names exposed by the renamed library. After updating the library sources, sync the
wheel so the installed configuration matches them.

Both shell launchers resolve paths from their own location, so they can be called
from any working directory. They use `uv` from `PATH` or `~/.local/bin/uv`;
set `UV_BIN=/path/to/uv` to choose another executable.

---

## Bash denylist

Open **Settings → Client → Conversations → Bash denylist** to add, edit, or
remove one literal fragment per line. Save an empty list to clear all entries.
ExMekh Agent stores the list in `data/bash-denylist.json`. The Bash hook checks
the submitted text case-insensitively before manual or automatic approval.
In **Approve via LLM**, the evaluator receives the current list in its system
prompt alongside the general rules for command safety.

The initial list covers common file-upload flags and documented API domains.
Literal matches include arguments and quoted text. Network enforcement depends
on the execution environment. The list applies to the Agent's Bash tool, while
provider requests, other tools, and subprocess network access follow their own
configuration. [curl options](https://curl.se/docs/manpage.html)
[Wget options](https://www.gnu.org/software/wget/manual/html_node/Download-Options.html)
[Model Studio endpoints](https://www.alibabacloud.com/help/en/model-studio/base-url)
[QwenCloud endpoints](https://qwenlm.github.io/qwen-code-docs/en/users/configuration/auth/)

Qwen documents running GGUF weights locally. A configured cloud endpoint
receives model inputs for inference. If you also use the separate Qwen Code
CLI, its default usage statistics go to Alibaba Cloud RUM and can be disabled
with `QWEN_USAGE_STATISTICS_ENABLED=false`. Its built-in search can make
separate requests to DashScope or Qwen's search service, depending on the
configured provider. [Local Qwen inference](https://qwen.readthedocs.io/en/stable/run_locally/llama.cpp.html)
[Model Studio data policy](https://www.alibabacloud.com/help/en/model-studio/data-retention-policy)
[Qwen Code usage statistics](https://github.com/QwenLM/qwen-code/blob/main/docs/users/support/tos-privacy.md#usage-statistics-and-telemetry)
[Qwen Code web search](https://github.com/QwenLM/qwen-code/blob/main/docs/developers/tools/web-search.md#built-in-web_search)

## Starting the Frontend

### Apple Silicon streamed Quick Chat

The [Metal roadmap](../docs/roadmaps/metal-apple-silicon-support-20261028.md)
now has real M5 Pro 24 GiB results for both Flash and Qwen27 at context **8192**,
prefill **64**, target-only and Responses with reasoning disabled. Actual Quick
Chat turns pass for both models, including the approximately 2500-token frontend
prompt. Separate runs fill 2048, 4096 and 8176 input positions and verify prefix,
checkpoint and continuation state. See the
[streaming qualification](../docs/performance/metal-apple-silicon-20261031/t06-t07/README.md).

Install the locked frontend dependencies once with `cd agent && uv sync --frozen`.
From the repository root, start Flash in the backend terminal:

```sh
set -a
source config/flash-metal-streamed.env.example
set +a
./start-ds4-server.sh --manual --host 127.0.0.1
```

In the frontend terminal, source the same profile:

```sh
set -a
source config/flash-metal-streamed.env.example
set +a
./agent/run.sh
```

For Qwen27, source `config/qwen27-metal-streamed.env.example` in both terminals
and use `./start-ds4-server.sh --manual --host 127.0.0.1` for that qualification profile. Start only one backend at
a time. Open [ExMekh Agent](http://127.0.0.1:8000) and choose **New Quick Chat**.
Profiles do not overwrite a saved `.env` file.

The 2 GiB weight cache is only one part of process memory. Persistent KV/GDN,
runtime and staging are accounted separately, with a 2 GiB host reserve.
Synchronous SSD reads preserve the original quantizations and keep Flash n-grams
on disk. First responses can take several minutes on the qualification machine.
These base profiles explicitly disable MTP, vision and the native suite; their
integrated qualification is recorded separately. The old
[resident 4096 profile](../config/qwen27-metal-quick.env.example) remains a
historical preparation profile with its original resource refusal.

### Qwen27 CUDA and native suite

On CUDA, start `DS4_CTX=26000 DS4_SUITE_CONFIG=config/native-suite.example.json ./start-ds4-server.sh --manual` from the repository root for a manually configured Qwen27 and the native Images/Embeddings
endpoints on the same `http://localhost:8080/v1` URL. It builds and runs
`ds4-server-suite` with `config/native-suite.example.json`, keeping context
26000, MTP and the matching vision encoder. Set `DS4_SUITE_CONFIG` to use your
own bundle configuration. Configure installed native libraries in
`config/native-suite.env` using `config/native-suite.env.example`; the
[native suite guide](../docs/architecture/native-suite-release.md) describes
the offline model and dependency preparation. An LLM-only `ds4-server` returns
`404 unknown endpoint` when the image tool calls `/v1/images/generations`.

For Qwen Flash CUDA, start `DS4_MODEL_PROFILE=flash ./start-ds4-server.sh --manual` from the repository
root. Its standard profile enables the qualified expert ring, explicit KV
streaming with 32768 resident cells, CUDA decode graphs/ranking and prefill
chunk 2048. The default context capacity is 64K; set `DS4_CTX` for an explicit
capacity. Native Qwen MTP remains enabled.
Dense projection columns retain the original 256-row arithmetic even for
larger prefill chunks. Set `DS4_PREFILL_CHUNK` or the existing cache variables
to override a setting; `DS4_FLASH_PROFILE=legacy` reproduces the previous
256-row launch for comparisons. The Qwen27 launcher keeps its own profile.
The [local qualification report](../docs/performance/qwen-flash-agent-launcher-20261008.md)
records numerical, state, vision and real-agent A/B results.

From the repository root in WSL:

```sh
./agent/run.sh
```

The launcher installs the locked dependencies when needed and starts the frontend.
From `agent/`, the equivalent command is `uv run --frozen exmekh-agent`.
The distribution and UI command are `exmekh-agent`; Python imports use
`exmekh_agent`. The framework CLI remains `exmekh-lib`.

Copy `.env.example` to `.env` to configure the application. Its web settings
are `EXMEKH_AGENT_HOST`, `EXMEKH_AGENT_PORT`, and `EXMEKH_AGENT_TITLE`. Existing
`.env` files using `FE_HOST`, `FE_PORT`, and `FE_TITLE` must use those new names.
Provider settings such as `BASE_URL`, `API_KEY`, and `DEFAULT_MODEL` stay the same.
The model selector and context bar refresh the provider's `/models` metadata at
startup and every 10 seconds. If the saved model is unavailable, the running
client selects an advertised model; supported aliases remain selectable. DS4
reports the allocated `--ctx`, so switching between Qwen Flash and Qwen 27B also
updates the displayed context capacity. Automatic discovery does not rewrite
`.env`; the Save button persists settings.
On startup, saved projects and chats that point to the previous library's bundled
`site-packages/qs/capabilities` are migrated to the installed library defaults.
Custom capabilities paths, conversation history, and approvals are preserved.

The application will open at:
[http://127.0.0.1:8000](http://127.0.0.1:8000)

---

## Running Tests

### Light-theme contrast audit

Run these commands from `agent/` with Playwright and Chromium installed.

```bash
uv run python -m tests.audit_theme_contrast
uv run python -m tests.audit_theme_contrast --data-dir data --output .test-tmp/contrast-local
uv run python -m tests.audit_theme_contrast --url http://127.0.0.1:8000 --width 390 --height 844
```

The audit defaults to demo conversations. `--data-dir` opens an isolated copy of the chat and project records with a mock provider. `--url` opens the running frontend. The audit discovers chat routes from the sidebar, captures each view, and saves the screenshots and `report.json` in the output directory.

`PASS` means all measured pairs met their WCAG 2.2 AA thresholds. `NOT PASS` includes measured ratios below the threshold. `WARNING` identifies cases such as gradients or incomplete captures that need review. Exit codes are `0` for PASS, `1` for NOT PASS and `2` for WARNING when there are no measured failures. Reports and screenshots can contain conversation content.

### Offline Unit Tests
Run the standard (offline) tests:
```shell
cd agent
uv run pytest
```

Tests run by module on all logical CPUs available to pytest by default, keeping
module fixtures on one worker. Real-provider `live` tests (excluding `mock`) and tests marked
`@pytest.mark.serial(reason="...")` run one at a time after all parallel workers
have finished, including fixture teardown. Clipboard tests use this marker
because the operating system clipboard is shared between browsers.
Use `-n 0` to debug without workers, or `-n 16` to choose a worker count.
`PYTEST_XDIST_AUTO_NUM_WORKERS=16 uv run pytest` sets the default for `-n auto`.
On WSL, automatic detection follows the CPU limit configured in `.wslconfig`;
Windows and WSL share the host CPU resources.
Browser servers use available localhost ports and isolated storage, so separate
pytest invocations can run concurrently. Server logs are retained in `.test-tmp`.

The test suite automatically enforces branch coverage and requires 100% on the
Python configuration, state, and ExMekh-Lib integration code. The calculation excludes the
`exmekh_agent.main` and `exmekh_agent.sync` entrypoints and the UI modules listed in `pyproject.toml`, which are verified by
functional and Playwright tests in the same suite. To run only a subset of tests,
use `--no-cov`; the threshold applies to the full suite.

To run quality checks and build distribution separately:

```shell
uv run ruff check src tests
uv run ruff format --check src tests
uv build
```

### Core setup and restart

```bash
uv run pytest -n 0 --no-cov tests/test_core_setup_e2e.py tests/test_core_lifecycle_e2e.py
```

The browser tests cover setup, progress, reconnecting, and the system settings
pages in desktop and mobile layouts. On Unix, the lifecycle test runs the real
Core management API and persists a profile in temporary storage. It uses local
test artifacts and a simulated inference worker, so it can run offline without
model weights or a GPU.

### Live End-to-End Tests
Tests with mock providers exercise the agent workflow without an LLM server:
```shell
cd agent
uv run pytest --no-cov -m mock
```

For a vision-enabled DS4 server, verify multiple images, PDF conversion and
follow-up turns through both APIs:

```shell
uv run pytest --no-cov --run-live -n 0 tests/test_images_live.py
```

DS4 accepts finite local `#/$defs/name` references emitted by nested Pydantic
output models, including nullable branches. All constraints remain active;
external references, recursive schemas and unsupported constraints return an
explicit error. Too little output budget fails instead of accepting partial JSON.

For a Flash server, verify strict Pydantic output through the installed client
with both Chat and Responses, streaming, thinking, greedy/sampled decoding,
nullable nested fields, Unicode and truncated-output rejection. Run against
one server at a time, first target-only and then MTP if enabled:

```shell
DS4_FLASH_STRUCTURED_BASE_URL=http://127.0.0.1:8080/v1 \
  uv run pytest --no-cov --run-live -n 0 tests/test_flash_structured_live.py
```

Set `DS4_FLASH_STRUCTURED_MODEL` to the actual model served by that endpoint to
reuse this SDK matrix with Qwen27 or another supported model. The default is
`qwen3.8-flash-next`; each run qualifies only the model actually loaded.

With the provider configured in `.env` available, run all tests with a real model (conversation, streaming, tools, persistence, title generation, and adversarial cases of `exit_agent`):
```shell
uv run pytest --no-cov --run-live -m "live and not mock" -s -v
```

`--run-live` enables tests that send requests to the model. Without this option (or `EXMEKH_AGENT_RUN_LIVE_TESTS=1`), the standard suite skips them; mock tests remain runnable.
Each adversarial case of `exit_agent` has a 90-second timeout. A timeout terminates the process and marks the case as skipped because recovery was not verified. Cases where the model does not produce the requested malformed payload are also skipped. Deterministic argument tests independently check omitted `items` and invalid item types.

---

## Package Structure

```
agent/
├── .env                  # BASE_URL, API_KEY, MODEL configuration
├── .env.example          # Environment variables template
├── .gitignore            # Git ignore rules
├── pyproject.toml        # uv configuration and dependencies
├── README.md             # Project documentation
├── .python-version      # Python 3.13
├── run.sh               # WSL launcher for the UI
├── sync_exmekh_lib.sh    # Build and install the sibling ExMekh-Lib sources
├── wheels/               # Synchronized exmekh_lib wheel
│   └── exmekh_lib-0.1.0-py3-none-any.whl
├── data/
│   ├── chats/           # JSON storage for conversations
│   └── projects/        # Shared project settings
└── src/
    └── exmekh_agent/
        ├── __init__.py
        ├── main.py       # NiceGUI entry point
        ├── config/
        │   ├── application.py # AppConfig and environment persistence
        │   ├── catalogs.py    # Owned settings and parameterized messages
        │   ├── resources/     # Provider, server, agents, storage, attachments,
        │   │                  # execution and formatting defaults (JSON)
        │   ├── presentation/  # Graph geometry, board policy, sanitization,
        │   │   └── controls/  # Control styles and icons by UI component (JSON)
        │   └── texts/         # UI, errors, logs and approval text by domain (JSON)
        ├── sync.py       # Python sync script
        ├── exmekh_bridge/
        │   ├── agents/        # Execution, collection, restoration and steering
        │   ├── capabilities/  # Capability catalog and design compilation
        │   ├── history/       # Recorded invocations, attachments and edits
        │   ├── providers/     # Provider integration and token accounting
        │   ├── tools/         # Tool events and command approval
        │   ├── resources/     # Packaged model instructions
        │   └── models/        # Public Pydantic model API
        │       ├── execution.py # Tool/skill lifecycle, timing and context usage
        │       ├── messages.py  # Messages, guidance and child conversations
        │       ├── settings.py  # Project settings and chat overrides
        │       └── sessions.py  # Conversation branches and input queues
        ├── utils/             # Shared functions, divided by responsibility
        │   ├── files.py        # Atomic writes and temporary-file cleanup
        │   ├── filenames.py    # Attachment filename normalization
        │   ├── formatting.py   # Bytes, tokens, percentages and durations
        │   ├── exceptions.py   # Exception-chain traversal and rendering
        │   ├── markdown.py     # Markdown/YAML front-matter parsing
        │   └── resources.py    # Cached JSON and text reads
        ├── state/             # Managed sessions, persistence and active turns
        └── ui/
            ├── agents/        # Agent board, selector and capability editor
            ├── chat/          # Timeline, input, message editor and controller
            ├── graph/         # Execution graph data, geometry and view
            ├── history/       # Raw inspector and JSON highlighting
            ├── navigation/    # Header, sidebar and new project dialog
            ├── settings/      # Application and project settings
            ├── shared/        # Disclosure, attachments, Markdown and outputs
            ├── resources/
            │   ├── templates/ # Escaped HTML and SVG templates
            │   ├── css/       # Stylesheets
            │   └── js/        # Browser interactions
            └── styles.py      # Style injection
```

Application defaults are divided by responsibility in `config/resources`;
`config/texts` contains static and parameterized copy, and
`config/presentation` contains layout, styles, icons and rendering policies.
`AppConfig` keeps its public API and environment overrides. Shared functions live
in `utils`; callers import them from the module that owns their responsibility.

UI text is resolved through `ui_text`, presentation configuration through
`presentation_config`, and HTML/SVG through `render_html`. The UI delegates catalog
and settings lookups to `config.catalogs`. Resource paths are relative to the
installed package. Templates escape dynamic values by default; only sanitized
or already rendered fragments are marked safe. Model instructions remain in
`exmekh_bridge/resources/prompts`. Protocol identifiers, model schema keys and
algorithmic operations belong to code; adjustable defaults and presentation belong
to the configuration resources.

The `exmekh_bridge.models` package preserves existing imports and JSON formats.
Invocation correlation belongs to the recorded-history adapter: chat and graph
use the same rules for regular tools, cached reads and legacy `function` replies.
Global settings apply on the UI event loop and persist an independent snapshot
in a worker. Failed persistence is visible in the form and can be retried.

See [architecture and responsibilities](docs/architecture.md) for the public APIs.

## DS4 integration

This checkout lives in `agent/`. The sibling `exmekh_lib/` source copy is ignored by
Git; the versioned wheel in `wheels/` is the runtime dependency. In WSL/Linux,
start `./start-ds4-server.sh` from the repository root for managed Core, then `./agent/run.sh` in a separate terminal.
The server listens while restoring the profile selected in Agent. The model
server uses port 8080 and the frontend uses port 8000. Set `API_TYPE=responses`
and keep the client context at or below the server allocation reported by `/v1/models`.
See [the DS4 frontend guide](../docs/agentic/frontend.md).

Browser tests use installed Edge when available and otherwise use Playwright Chromium.

The `.python-version` pins Python 3.13, matching the source environment and test baseline.

### Selecting the local inference model

In managed mode, select an available profile in **System settings → Server → Models**.
**Catalog** lists the optional image and embedding models. **Installed** shows
the models whose files are already on the server. Choose **Enable** or **Disable**
on an optional model, then apply the reviewed profile. **Remove files** frees
disk space after you disable a model whose files Core manages.
The **Agent** menu in a managed chat also lets you select **Qwen Image 2.1
Turbo** and **Google EmbeddingGemma 2** and review the changes to the shared
Core profile. Flash Next offers them with CUDA streaming on SM 8.6 and with
Metal SSD streaming. Qwen Image loads weight blocks from the local bundle when
the available memory calls for streaming.
On qualified CUDA SM 8.6 hardware, Flash Next uses its standard tiered cache
profile with a 2,048-token prefill chunk and a recommended 65,536-token context
when memory permits. The context field can be increased up to the estimated ceiling.
Core waits for an idle worker before switching models. **Stop active requests**
is available on the server overview and profile review while Core is busy.
From the repository root, use these commands for manual native profiles:

```sh
./start-ds4-server.sh --manual  # Qwen27B: MTP, context 22593 on CUDA
DS4_MODEL_PROFILE=flash ./start-ds4-server.sh --manual  # Flash Next: CUDA context 65536
```

Start the frontend with `./agent/run.sh` in another terminal. Model discovery
reads the real server model and allocated context. The CUDA Flash profile uses
its matching projector and tiered cache. Both manual CUDA profiles default to MTP.

The launcher accepts `--print-command` to review the exact command without
loading weights. `DS4_CTX`, `DS4_PREFILL_CHUNK`, `DS4_MODEL`, `DS4_VISION_MODEL`
and `DS4_KV_DISK_DIR` can override the profile. An empty vision path disables
vision; an empty KV directory disables the shared launcher's KV disk arguments.
See [Flash pipeline qualification](../docs/performance/qwen38-flash-pipeline-20261004.md)
for measured scenarios and remaining limits.

## Architecture

[Component responsibilities](docs/architecture.md) documents the public APIs for
agent designs, capability storage, profile selection, message editing, and output
expansion, together with the regression checks performed during the review.

Native image generation completes before inference resumes, so the shared native
service can restore the text model and deliver the generated images as one tool
result. Multiple image calls run in order. When images are excluded from model
context, the icon below each preview stages it as an attachment to the next input.
