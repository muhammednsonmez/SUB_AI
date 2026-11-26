# SUB_AI kurulum / installer  (Windows 10/11, PowerShell 5.1+)
# Eksik olanlari kurar, kurulu olanlari atlar: Python, sanal ortam + paketler, NVIDIA kutuphaneleri,
# FFmpeg, Ollama, donanima uygun ceviri modeli, Whisper modeli, masaustu kisayolu.
# Installs what is missing, skips what is already there.

# Not: "Stop" kullanilmaz; PS 5.1'de yerel komutlarin stderr ciktisi hataya donusup betigi durdurur.
$ErrorActionPreference = "Continue"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch {}
Set-Location -LiteralPath $PSScriptRoot

$TR = (Get-UICulture).Name -like "tr*"
function Say($tr, $en, $color = "Gray") { if ($TR) { Write-Host $tr -ForegroundColor $color } else { Write-Host $en -ForegroundColor $color } }
function Ok($tr, $en)   { Say "  [OK] $tr" "  [OK] $en" "Green" }
function Step($tr, $en) { Write-Host ""; Say "== $tr" "== $en" "Cyan" }
function Warn($tr, $en) { Say "  [!] $tr" "  [!] $en" "Yellow" }
function Fail($tr, $en) { Say "  [X] $tr" "  [X] $en" "Red"; Read-Host "Enter"; exit 1 }
function Ask($tr, $en) {
    $a = Read-Host ($(if ($TR) { "$tr [E/h]" } else { "$en [Y/n]" }))
    return ($a -eq "" -or $a -match "^(e|evet|y|yes)$")
}
function Refresh-Path {
    $m = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $u = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$m;$u"
}
function Has($cmd) { return [bool](Get-Command $cmd -ErrorAction SilentlyContinue) }
function Winget-Install($id, $nameTr, $nameEn) {
    if (-not (Has "winget")) {
        Fail "winget bulunamadi. $nameTr'i elle kur ve bu dosyayi tekrar calistir." "winget not found. Install $nameEn manually and run this again."
    }
    Say "  $nameTr kuruluyor (winget)..." "  Installing $nameEn (winget)..."
    winget install -e --id $id --accept-package-agreements --accept-source-agreements --silent
    if ($LASTEXITCODE -ne 0) { Warn "winget cikis kodu $LASTEXITCODE" "winget exit code $LASTEXITCODE" }
    Refresh-Path
}

Say "SUB_AI kurulumu - eksikler kurulacak, kurulu olanlar atlanacak." "SUB_AI setup - missing parts are installed, existing ones skipped." "White"

# --------------------------------------------------------------------------- Python
Step "Python" "Python"
function Find-Python {
    $cands = @()
    if (Has "py") { foreach ($v in "3.12", "3.11", "3.10", "3.13") { $cands += ,@("py", "-$v") } }
    $cands += ,@("python")
    $cands += ,@("$env:LOCALAPPDATA\Programs\Python\Python312\python.exe")
    foreach ($c in $cands) {
        try {
            $exe = $c[0]; $args_ = @(); if ($c.Count -gt 1) { $args_ = $c[1..($c.Count - 1)] }
            $out = & $exe @args_ -c "import sys; print('%d.%d' % sys.version_info[:2]); print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $out) {
                $ver = [version]$out[0]
                if ($ver -ge [version]"3.9" -and $ver -lt [version]"3.14") { return $out[1] }
            }
        } catch {}
    }
    return $null
}
$venvPy = Join-Path $PSScriptRoot "subaivenv\Scripts\python.exe"
if (Test-Path $venvPy) {
    Ok "Sanal ortam zaten var (subaivenv)." "Virtual environment already exists (subaivenv)."
} else {
    $py = Find-Python
    if (-not $py) {
        Winget-Install "Python.Python.3.12" "Python 3.12" "Python 3.12"
        $py = Find-Python
        if (-not $py) { Fail "Python kurulamadi. python.org'dan 3.12 kur ve tekrar dene." "Python install failed. Install 3.12 from python.org and retry." }
    }
    Ok "Python: $py" "Python: $py"
    Say "  Sanal ortam olusturuluyor..." "  Creating virtual environment..."
    & $py -m venv subaivenv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $venvPy)) { Fail "Sanal ortam olusturulamadi." "Could not create the virtual environment." }
}

# --------------------------------------------------------------------------- Paketler / packages
Step "Python paketleri" "Python packages"
& $venvPy -m pip install --upgrade pip --quiet
& $venvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Fail "Paket kurulumu basarisiz (internet baglantisini kontrol et)." "Package install failed (check your internet connection)." }
Ok "Paketler hazir." "Packages ready."

# --------------------------------------------------------------------------- NVIDIA
Step "GPU (NVIDIA)" "GPU (NVIDIA)"
$vram = 0
if (Has "nvidia-smi") {
    try {
        $line = (& nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits | Select-Object -First 1)
        $parts = $line.Split(","); $vram = [int]([double]$parts[1].Trim())
        Ok "$($parts[0].Trim()) ($vram MB)" "$($parts[0].Trim()) ($vram MB)"
    } catch { Warn "nvidia-smi okunamadi." "Could not read nvidia-smi." }
    $hasCudnn = $false
    foreach ($d in ($env:Path.Split(";") + (Get-ChildItem "$env:ProgramFiles\NVIDIA\CUDNN" -Directory -Recurse -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }))) {
        if ($d -and (Test-Path (Join-Path $d "cudnn_ops64_9.dll"))) { $hasCudnn = $true; break }
    }
    $pipCudnn = & $venvPy -c "import importlib.util as u; print(bool(u.find_spec('nvidia.cudnn')))" 2>$null
    if ($hasCudnn -or $pipCudnn -eq "True") {
        Ok "cuDNN 9 bulundu." "cuDNN 9 found."
    } else {
        Say "  CUDA/cuDNN kutuphaneleri kuruluyor (~1 GB)..." "  Installing CUDA/cuDNN libraries (~1 GB)..."
        & $venvPy -m pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
        if ($LASTEXITCODE -ne 0) { Warn "CUDA kutuphaneleri kurulamadi: program CPU ile calisir." "CUDA libraries failed: the app will use the CPU." }
    }
} else {
    Warn "NVIDIA GPU bulunamadi: konusma tanima CPU ile calisir (daha yavas ama calisir)." "No NVIDIA GPU: speech recognition runs on CPU (slower, but works)."
}

# --------------------------------------------------------------------------- FFmpeg
Step "FFmpeg" "FFmpeg"
$localFF = Join-Path $PSScriptRoot "ffmpeg\bin"
if (Test-Path (Join-Path $localFF "ffprobe.exe")) { $env:Path = "$localFF;$env:Path" }
if ((Has "ffmpeg") -and (Has "ffprobe")) {
    Ok "FFmpeg kurulu." "FFmpeg installed."
} else {
    Winget-Install "Gyan.FFmpeg" "FFmpeg" "FFmpeg"
    if (-not ((Has "ffmpeg") -and (Has "ffprobe"))) {
        Warn "FFmpeg kuruldu ama bu pencere goremiyor; bilgisayari yeniden baslattiktan sonra calisir." "FFmpeg installed but not visible in this window yet; it will work after a restart."
    } else { Ok "FFmpeg kuruldu." "FFmpeg installed." }
}

# --------------------------------------------------------------------------- Ollama
Step "Ollama (ceviri)" "Ollama (translation)"
$ollamaExe = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
if (-not (Has "ollama") -and -not (Test-Path $ollamaExe)) {
    if (Ask "Ceviri icin Ollama gerekli. Kurulsun mu?" "Ollama is needed for translation. Install it?") {
        Winget-Install "Ollama.Ollama" "Ollama" "Ollama"
    } else { Warn "Ollama atlandi: sadece konusulan dilde altyazi uretilir." "Ollama skipped: subtitles only in the spoken language." }
}
if (Has "ollama") { $ollama = "ollama" } elseif (Test-Path $ollamaExe) { $ollama = $ollamaExe } else { $ollama = $null }
if ($ollama) {
    $up = $false
    try { Invoke-RestMethod "http://localhost:11434/api/tags" -TimeoutSec 3 -ErrorAction Stop | Out-Null; $up = $true } catch {}
    if (-not $up) {
        Say "  Ollama baslatiliyor..." "  Starting Ollama..."
        Start-Process -FilePath $ollama -ArgumentList "serve" -WindowStyle Hidden
        for ($i = 0; $i -lt 20 -and -not $up; $i++) {
            Start-Sleep 1
            try { Invoke-RestMethod "http://localhost:11434/api/tags" -TimeoutSec 2 -ErrorAction Stop | Out-Null; $up = $true } catch {}
        }
    }
    if ($up) {
        Ok "Ollama calisiyor." "Ollama is running."
        if ($vram -ge 11000) { $model = "qwen3:14b"; $size = "9.3 GB" } else { $model = "gemma3:4b"; $size = "3.3 GB" }
        $installed = (& $ollama list) -join "`n"
        if ($installed -match [regex]::Escape($model)) {
            Ok "Ceviri modeli kurulu: $model" "Translation model installed: $model"
        } elseif (Ask "Bilgisayarin icin onerilen ceviri modeli: $model ($size indirme). Indirilsin mi?" "Recommended translation model for this PC: $model ($size download). Download it?") {
            & $ollama pull $model
        }
    } else { Warn "Ollama baslatilamadi; Ollama uygulamasini elle ac." "Could not start Ollama; open the Ollama app manually." }
}

# --------------------------------------------------------------------------- Whisper modeli
Step "Konusma tanima modeli" "Speech recognition model"
Say "  large-v3-turbo indiriliyor/kontrol ediliyor (~1.6 GB, ilk seferde)..." "  Downloading/checking large-v3-turbo (~1.6 GB, first time only)..."
& $venvPy -c "from faster_whisper import WhisperModel; WhisperModel('large-v3-turbo', device='cpu', compute_type='int8'); print('ok')"
if ($LASTEXITCODE -ne 0) { Warn "Model indirilemedi; ilk calistirmada tekrar denenecek." "Model download failed; it will be retried on first use." } else { Ok "Model hazir." "Model ready." }

# --------------------------------------------------------------------------- Kisayol / shortcut
Step "Masaustu kisayolu" "Desktop shortcut"
try {
    $desk = [Environment]::GetFolderPath("Desktop")
    $sc = (New-Object -ComObject WScript.Shell -ErrorAction Stop).CreateShortcut((Join-Path $desk "SUB_AI.lnk"))
    $sc.TargetPath = Join-Path $PSScriptRoot "SUB_AI.bat"
    $sc.WorkingDirectory = $PSScriptRoot
    $sc.Save()
    Ok "Masaustune 'SUB_AI' kisayolu eklendi." "Added 'SUB_AI' shortcut to the desktop."
} catch { Warn "Kisayol olusturulamadi." "Could not create the shortcut." }

Write-Host ""
Say "Kurulum tamamlandi. Baslatmak icin masaustundeki SUB_AI kisayoluna cift tikla." "Setup complete. Double-click the SUB_AI shortcut on your desktop to start." "Green"
Read-Host "Enter"
