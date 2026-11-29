; Jeveration-Test for Windows. Built by build-setup.ps1, which assembles build\stage and passes AppVersion and StageDir.
; Installs per user without admin rights. After copying the files, setup\install.ps1 fetches Python, the packages and
; the models; its progress shows in percent on the installing page. "Repair Jeveration-Test" in the Start menu runs it
; again in a console with a progress bar.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef StageDir
  #define StageDir "build\stage"
#endif

[Setup]
AppId={{5D3E9A71-2C4B-4F8E-9B16-7A0C3E52D4F8}
AppName=Jeveration-Test
AppVersion={#AppVersion}
AppVerName=Jeveration-Test {#AppVersion}
AppPublisher=Mantux775
AppPublisherURL=https://github.com/Mantux775/ComfyUI-and-side-Projects/tree/main/Jeveration-Test
AppSupportURL=https://github.com/Mantux775/ComfyUI-and-side-Projects/issues
DefaultDirName={localappdata}\Programs\Jeveration-Test
DefaultGroupName=Jeveration-Test
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.19041
OutputDir=build
OutputBaseFilename=Jeveration-Test-Setup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
SetupIconFile={#StageDir}\app\icon.ico
UninstallDisplayIcon={app}\app\icon.ico
UninstallDisplayName=Jeveration-Test
CloseApplications=no
InfoBeforeFile=BEFORE_INSTALL.txt
; venvs 10 GB, uv's cache up to 7 GB while installing; the models (18 to 50 GB) are downloaded later in the app
ExtraDiskSpaceRequired=20000000000
; Inno 6.5+ enables Windows' RedirectionGuard and every child process inherits it; uv then fails on its own Python
; junction ("untrusted mount point", os error 448). The protection targets elevated installers; this one runs per user.
RedirectionGuard=no

[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "{#StageDir}\app\*"; DestDir: "{app}\app"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\upstream\*"; DestDir: "{app}\upstream"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\setup\*"; DestDir: "{app}\setup"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\tools\*"; DestDir: "{app}\tools"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\licenses\*"; DestDir: "{app}\licenses"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#StageDir}\Jeveration-Test.cmd"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#StageDir}\comfyui\*"; DestDir: "{app}\comfyui"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\Jeveration-Test"; Filename: "{app}\Jeveration-Test.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\app\icon.ico"
Name: "{group}\Repair Jeveration-Test"; Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup\install.ps1"" -App ""{app}"" -Pause"; WorkingDir: "{app}"; IconFilename: "{app}\app\icon.ico"
Name: "{group}\Uninstall Jeveration-Test"; Filename: "{uninstallexe}"
Name: "{autodesktop}\Jeveration-Test"; Filename: "{app}\Jeveration-Test.cmd"; WorkingDir: "{app}"; IconFilename: "{app}\app\icon.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\Jeveration-Test.cmd"; WorkingDir: "{app}"; Description: "Start Jeveration-Test now"; Flags: postinstall nowait skipifsilent shellexec; Check: RuntimeOk

[UninstallRun]
Filename: "{sys}\WindowsPowerShell\v1.0\powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup\stop.ps1"""; Flags: runhidden waituntilterminated; RunOnceId: "StopApp"

[UninstallDelete]
; Only what the app and install.ps1 put there; the setup accepts only an empty folder (NextButtonClick).
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\venv"
Type: filesandordirs; Name: "{app}\comfy-venv"
Type: filesandordirs; Name: "{app}\comfy-data"
Type: filesandordirs; Name: "{app}\comfyui"
Type: filesandordirs; Name: "{app}\models"
Type: filesandordirs; Name: "{app}\upstream"
Type: filesandordirs; Name: "{app}\app"
Type: filesandordirs; Name: "{app}\setup"
Type: filesandordirs; Name: "{app}\tools"
Type: filesandordirs; Name: "{app}\licenses"
Type: filesandordirs; Name: "{app}\.uv-cache"
Type: files; Name: "{app}\install.log"
Type: files; Name: "{app}\comfyui.log"
Type: files; Name: "{app}\settings.json"
Type: dirifempty; Name: "{app}"

[Code]
var
  GpuLine: String;
  RuntimeFailed: Boolean;
  SetupError: String;

procedure CaptureFirstLine(const S: String; const Error, FirstLine: Boolean);
begin
  if not Error and (GpuLine = '') and (Trim(S) <> '') then
    GpuLine := Trim(S);
end;

{ install.ps1 -Gui reports '##PROGRESS <per mille> <status>|<detail>' and '##ERROR <message>'; Inno calls this for
  every line while the script runs and keeps the window responsive }
procedure InstallLine(const S: String; const Error, FirstLine: Boolean);
var
  Rest: String;
  P, PerMille: Integer;
begin
  Log('install.ps1: ' + S);
  if Copy(S, 1, 11) = '##PROGRESS ' then
  begin
    Rest := Copy(S, 12, Length(S));
    P := Pos(' ', Rest);
    PerMille := StrToIntDef(Copy(Rest, 1, P - 1), -1);
    Rest := Copy(Rest, P + 1, Length(Rest));
    if (PerMille >= 0) and (PerMille <= 1000) then
      WizardForm.ProgressGauge.Position := PerMille;
    P := Pos('|', Rest);
    if P > 0 then
    begin
      WizardForm.StatusLabel.Caption := Copy(Rest, 1, P - 1);
      WizardForm.FilenameLabel.Caption := Copy(Rest, P + 1, Length(Rest));
    end
    else
      WizardForm.StatusLabel.Caption := Rest;
  end
  else if Copy(S, 1, 8) = '##ERROR ' then
    SetupError := Copy(S, 9, Length(S));
end;

function RuntimeOk: Boolean;
begin
  Result := not RuntimeFailed;
end;

{ field N (0-based) of the comma-separated nvidia-smi line }
function Field(const Line: String; N: Integer): String;
var
  S: String;
  P, I: Integer;
begin
  S := Line;
  for I := 1 to N do
  begin
    P := Pos(',', S);
    if P = 0 then
    begin
      Result := '';
      exit;
    end;
    S := Copy(S, P + 1, Length(S));
  end;
  P := Pos(',', S);
  if P > 0 then
    S := Copy(S, 1, P - 1);
  Result := Trim(S);
end;

function DriverMajor: Integer;
var
  V: String;
begin
  V := Field(GpuLine, 2);
  if Pos('.', V) > 0 then
    V := Copy(V, 1, Pos('.', V) - 1);
  Result := StrToIntDef(V, 0);
end;

function InitializeSetup: Boolean;
var
  ResultCode, MiB: Integer;
begin
  Result := True;
  GpuLine := '';
  try
    ExecAndLogOutput(ExpandConstant('{sys}\nvidia-smi.exe'), '--query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits',
      '', SW_HIDE, ewWaitUntilTerminated, ResultCode, @CaptureFirstLine);
  except
    GpuLine := '';
  end;
  Log('GPU: ' + GpuLine);
  if GpuLine = '' then
  begin
    Result := SuppressibleMsgBox('No NVIDIA graphics card was found. Jeveration-Test needs one with CUDA and 16 GB of VRAM; ' +
      'it will not run without one.' + #13#10#13#10 + 'Install anyway?', mbConfirmation, MB_YESNO, IDYES) = IDYES;
    exit;
  end;
  MiB := StrToIntDef(Field(GpuLine, 1), 0);
  if (MiB > 0) and (MiB < 15000) then
    Result := SuppressibleMsgBox(Format('Your graphics card (%s) has %d GB of VRAM. Jeveration takes about 14 GB and does not ' +
      'start with less.', [Field(GpuLine, 0), (MiB + 512) div 1024]) + #13#10#13#10 + 'Install anyway?',
      mbConfirmation, MB_YESNO, IDYES) = IDYES
  else if DriverMajor < 570 then
    Result := SuppressibleMsgBox(Format('The NVIDIA driver %s is older than 570. PyTorch with CUDA 12.8 may not start; please ' +
      'update the driver first.', [Field(GpuLine, 2)]) + #13#10#13#10 + 'Install anyway?',
      mbConfirmation, MB_YESNO, IDYES) = IDYES
  else if DriverMajor < 580 then
    Result := SuppressibleMsgBox(Format('The NVIDIA driver %s runs the drafts, but the final images (PyTorch with CUDA 13) ' +
      'need driver 580 or newer. Please update the driver before you make a final image.', [Field(GpuLine, 2)]) + #13#10#13#10 +
      'Continue?', mbConfirmation, MB_YESNO, IDYES) = IDYES;
end;

function DirIsEmpty(const Dir: String): Boolean;
var
  FindRec: TFindRec;
begin
  Result := True;
  if FindFirst(AddBackslash(Dir) + '*', FindRec) then
  try
    repeat
      if (FindRec.Name <> '.') and (FindRec.Name <> '..') then
        Result := False;
    until (not Result) or (not FindNext(FindRec));
  finally
    FindClose(FindRec);
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Dir: String;
begin
  Result := True;
  if CurPageID = wpSelectDir then
  begin
    Dir := WizardDirValue;
    { uninstalling deletes the folders the app puts there (models, venv ...): only an empty or our own folder }
    if DirExists(Dir) and not FileExists(AddBackslash(Dir) + 'app\jeveration_test.py') and not DirIsEmpty(Dir) then
    begin
      SuppressibleMsgBox('Please choose an empty folder or a new one, for example ' + AddBackslash(Dir) + 'Jeveration-Test.',
        mbError, MB_OK, IDOK);
      Result := False;
    end;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  ResultCode: Integer;
begin
  Result := '';
  { an update: stop a running Jeveration-Test first (its Python files and DLLs are in use) }
  if FileExists(ExpandConstant('{app}\setup\stop.ps1')) then
    Exec(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
      '-NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}\setup\stop.ps1') + '"', '',
      SW_HIDE, ewWaitUntilTerminated, ResultCode);
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
begin
  if CurStep <> ssPostInstall then
    exit;
  WizardForm.ProgressGauge.Min := 0;
  WizardForm.ProgressGauge.Max := 1000;
  WizardForm.ProgressGauge.Position := 0;
  WizardForm.StatusLabel.Caption := 'Setting up Python and the packages ...';
  WizardForm.FilenameLabel.Caption := '';
  SetupError := '';
  if not ExecAndLogOutput(ExpandConstant('{sys}\WindowsPowerShell\v1.0\powershell.exe'),
       '-NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}') + '\setup\install.ps1" -App "' +
       ExpandConstant('{app}') + '" -Gui',
       ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, ResultCode, @InstallLine) or (ResultCode <> 0) then
  begin
    RuntimeFailed := True;
    SuppressibleMsgBox('Setting up Python or the packages did not finish.' + #13#10#13#10 + SetupError + #13#10#13#10 +
      'The log is ' + ExpandConstant('{app}') + '\install.log. Start "Repair Jeveration-Test" from the ' +
      'Start menu to try again.', mbError, MB_OK, IDOK);
  end;
end;
