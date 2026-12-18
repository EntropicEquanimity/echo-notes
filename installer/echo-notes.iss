; Inno Setup 6 script for EchoNotes-Setup.exe. Build it with installer\build.ps1, which stages
; installer\build\runtime and installer\build\app first and passes AppVersion.
;
; Layout of an install: {app}\runtime (private Python 3.14 and its packages) and {app}\app (the
; app; PROJECT_ROOT). The app writes config.json, echo_notes.log and models\ inside {app}\app,
; so it is installed per user, without admin rights, where the user can write.

#ifndef AppVersion
  #define AppVersion "0.0.0-dev"
#endif

[Setup]
; Never change AppId: upgrades and the uninstaller find the existing install through it
AppId={{201FF061-746E-4EAA-8FA9-D0C246C98B3E}
AppName=Echo Notes
AppVersion={#AppVersion}
AppVerName=Echo Notes {#AppVersion}
AppPublisher=EntropicEquanimity
AppPublisherURL=https://github.com/EntropicEquanimity/echo-notes
AppSupportURL=https://github.com/EntropicEquanimity/echo-notes/issues
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\EchoNotes
DisableProgramGroupPage=yes
DefaultGroupName=Echo Notes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
SetupIconFile=build\app\echo_notes.ico
UninstallDisplayIcon={app}\app\echo_notes.ico
UninstallDisplayName=Echo Notes
OutputDir=output
OutputBaseFilename=EchoNotes-Setup
; Close a running Echo Notes before replacing its files. pythonw.exe has no window to ask
; politely, so "force" ends it when the polite request is ignored. Do not restart it afterwards.
CloseApplications=force
RestartApplications=no
; The speech model (about 1.6 GB) downloads on first launch into the Hugging Face cache. Inno adds
; this to the size of the files it copies (about 2.3 GB), so the space it asks for is about 4 GB.
ExtraDiskSpaceRequired=1700000000
Compression=lzma2/ultra64
SolidCompression=yes
LZMAUseSeparateProcess=yes
LZMANumBlockThreads=4

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "build\runtime\*"; DestDir: "{app}\runtime"; Flags: ignoreversion recursesubdirs createallsubdirs
; The user's own files are excluded so an upgrade can never replace them (the staged app has none
; of them anyway). start_echo_notes.bat is a developer launcher that needs a .venv: not shipped.
Source: "build\app\*"; DestDir: "{app}\app"; Excludes: "\config.json,\speakers.json,\echo_notes.log,\models,\start_echo_notes.bat"; Flags: ignoreversion recursesubdirs createallsubdirs
; The two bundled speaker models (public files, SHA-256-checked by scripts\download_models.py at
; build time) are listed by name, so an upgrade replaces exactly these with the new release's copies
; and never touches anything else in models\ (Inno only writes the files listed here and never
; deletes unlisted ones). They stay after uninstall with the rest of models\ (the user's folder).
; config.json and speakers.json are never in this list (see the Excludes above).
Source: "build\app\models\3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"; DestDir: "{app}\app\models"; Flags: ignoreversion uninsneveruninstall
Source: "build\app\models\sherpa-onnx-pyannote-segmentation-3-0\*"; DestDir: "{app}\app\models\sherpa-onnx-pyannote-segmentation-3-0"; Flags: ignoreversion uninsneveruninstall recursesubdirs createallsubdirs

[InstallDelete]
; Before copying, an upgrade removes the program folders it replaces, so files dropped from a newer
; release (old packages, duplicate dist-info, removed modules) do not linger. These folders hold
; only shipped code: config.json, echo_notes.log and models\ sit beside them in {app}\app and are
; not touched, and nothing outside {app} is.
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app\backend"
Type: filesandordirs; Name: "{app}\app\frontend"
Type: filesandordirs; Name: "{app}\app\scripts"

[Icons]
Name: "{autoprograms}\Echo Notes"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "launch.py"; WorkingDir: "{app}\app"; IconFilename: "{app}\app\echo_notes.ico"
Name: "{autodesktop}\Echo Notes"; Filename: "{app}\runtime\pythonw.exe"; Parameters: "launch.py"; WorkingDir: "{app}\app"; IconFilename: "{app}\app\echo_notes.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\runtime\pythonw.exe"; Parameters: "launch.py"; WorkingDir: "{app}\app"; Description: "Launch Echo Notes"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Python leaves __pycache__ folders and the app leaves a log; remove those with the program files.
; Left alone: {app}\app\config.json (settings), {app}\app\models\ (speaker models), and everything
; outside the install folder (meetings and speakers.json in the notes folder, the Hugging Face
; model cache in %USERPROFILE%\.cache\huggingface).
Type: filesandordirs; Name: "{app}\runtime"
Type: filesandordirs; Name: "{app}\app\backend"
Type: filesandordirs; Name: "{app}\app\frontend"
Type: filesandordirs; Name: "{app}\app\scripts"
Type: filesandordirs; Name: "{app}\app\__pycache__"
Type: files; Name: "{app}\app\echo_notes.log"
