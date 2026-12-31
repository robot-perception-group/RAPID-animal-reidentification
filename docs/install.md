# Install

The install script downloads everything RAPID needs into the RAPID folder. Follow the steps for your system:
[Windows](#windows) or [Linux](#linux).

## Windows

### Install on Windows

1. Download RAPID:

    === "Zip file"

        - On the [releases page](https://github.com/robot-perception-group/RAPID-animal-reidentification/releases/latest),
          click **Source code (zip)**.
        - Unblock the zip file, otherwise Windows may block the installation: right-click it, choose **Properties**, tick
          **Unblock** at the bottom and click **OK**.
        - Extract it to a folder of your choice.

    === "Git"

        In a terminal, in the folder where RAPID should go:

        ```
        git clone https://github.com/robot-perception-group/RAPID-animal-reidentification.git
        ```

2. Open the `scripts` folder and double-click **`install_on_windows`**. The install takes a few seconds.

### Run RAPID on Windows

- **Start screen**: double-click the **RAPID** shortcut on the desktop, or `run_GUI_windows` in the `scripts` folder. Then
  follow the [Quick start](quick-start.md).
- **Without a window**: double-click `run_RAPID_windows` in the `scripts` folder. It runs RAPID with
  `config/config_RAPID.yaml`.

To use the commands in a terminal instead, open the Command Prompt in the RAPID folder and activate the environment first:

```bat
.venv\Scripts\activate.bat
```

Then open the start screen:

```bat
RAPID-GUI
```

Or run RAPID with `config/config_RAPID.yaml`, without a window:

```bat
RAPID
```

Smart App Control may block these commands ([more](#if-the-install-fails)).

## Linux

### Install on Linux

1. Download RAPID:

    === "Archive"

        On the [releases page](https://github.com/robot-perception-group/RAPID-animal-reidentification/releases/latest),
        click **Source code (tar.gz)** or **(zip)**, and extract it.

    === "Git"

        In a terminal, in the folder where RAPID should go:

        ```bash
        git clone https://github.com/robot-perception-group/RAPID-animal-reidentification.git
        ```

2. Open a terminal in the `scripts` folder and run:

    ```bash
    chmod +x install_on_linux.sh
    ./install_on_linux.sh
    ```

### Run RAPID on Linux

- **Start screen**: open **RAPID** from the applications menu or the desktop. Then follow the
  [Quick start](quick-start.md).
- **In a terminal**: open it in the RAPID folder and activate the environment first:

    ```bash
    source .venv/bin/activate
    ```

    Then open the start screen:

    ```bash
    RAPID-GUI
    ```

    Or run RAPID with `config/config_RAPID.yaml`, without a window:

    ```bash
    RAPID
    ```

## Install options

The install script installs the core with the screens (`gui`). You can also install only the **core**, e.g. on an edge
device, or add the viewpoint estimation.

| Install | What it adds | Needed for |
|---|---|---|
| `rapid` (the core) | – | the `RAPID` command and everything it writes, plots included |
| `rapid[gui]` | Qt (PySide6) | the start screen with everything it opens: the review, FalseTagFinder, cropping and renaming |
| `rapid[viewpoint]` | torch, ultralytics | `viewpoint_enabled` in the config (zebras) |

**Install only the core**, in a terminal in the `scripts` folder:

=== "Windows"

    ```bat
    .\install_on_windows core
    ```

=== "Linux"

    ```bash
    ./install_on_linux.sh --core
    ```

**Change an install later**, in a terminal in the RAPID folder. Run the one command you want:

=== "Windows"

    Only the core:

    ```bat
    tools\uv\uv.exe sync --locked --no-dev
    ```

    The normal install:

    ```bat
    tools\uv\uv.exe sync --locked --no-dev --extra gui
    ```

    With viewpoint estimation:

    ```bat
    tools\uv\uv.exe sync --locked --no-dev --extra gui --extra viewpoint
    ```

=== "Linux"

    Only the core:

    ```bash
    tools/uv/uv sync --locked --no-dev
    ```

    The normal install:

    ```bash
    tools/uv/uv sync --locked --no-dev --extra gui
    ```

    With viewpoint estimation:

    ```bash
    tools/uv/uv sync --locked --no-dev --extra gui --extra viewpoint
    ```

!!! warning "The viewpoint install is large"
    It installs torch. On Linux, torch comes with the NVIDIA CUDA packages: several GB to download.

## If the install fails

### Windows blocks a file

- **"Smart App Control blocked a file that may be unsafe"** when you double-click `install_on_windows`: the zip was not
  unblocked before extracting. Right-click `install_on_windows`, choose **Properties**, tick **Unblock**, click **OK**
  and double-click it again.
- **"An Application Control policy has blocked this file"** (Windows 11): Smart App Control blocks programs it does not
  know. It is on by default on new Windows 11 computers.
    - Start RAPID with the **RAPID** shortcut, `run_GUI_windows` or `run_RAPID_windows`. They work with Smart App Control
      on; `RAPID` and `RAPID-GUI` in a terminal do not.
    - If the message appears when you [change an install](#install-options): delete the `.venv` folder in the RAPID
      folder, then run the command again. To go back to the normal install, double-click `install_on_windows` instead; it
      replaces the `.venv` folder itself.
    - If the message still appears, [open an issue](contribute.md#report-a-bug-or-ask-for-a-feature) with the name of the
      blocked file, which is in the message.
    - You can turn Smart App Control off in Windows Security (App & browser control), but this lowers the protection of
      the whole computer. On some computers it can only be turned on again by resetting or reinstalling Windows.
- **"RAPID's default search (annoy) cannot be used because Windows blocked it"**: RAPID still works, with its own exact
  search. Results may differ slightly, and large databases take longer
  ([more](how-it-works.md#with-and-without-annoy)).

### Other problems

- **Errors when importing `cv2`**: do not install `opencv-python` into RAPID's environment. It overwrites files of
  `opencv-python-headless`, which RAPID uses. Run the install script again to repair it.
- **Anything else**: run the script from a terminal, so its output stays on the screen, and
  [open an issue](contribute.md#report-a-bug-or-ask-for-a-feature) with that output.
