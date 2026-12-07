# itch.io store assets, Windows portable ZIP, and 5-minute 1080p30 YouTube gameplay builder
# for CRV Science Cellular Atlas (CytoHearth v1.7.0).
#
# Outputs:
#   store\itch\cover-630x500.png                  itch.io featured cover (630 x 500)
#   store\itch\cover-1260x1000.png                itch.io HiDPI 2x cover (1260 x 1000)
#   store\itch\banner-1920x480.png                itch.io project header banner (1920 x 480)
#   store\itch\screenshots\01-*.png .. 10-*.png   10 x 1920 x 1080 WGPU 4x MSAA screenshots
#   store\youtube\youtube-thumbnail-1280x720.png  YouTube thumbnail (1280 x 720)
#   out\itch\crvscience-cellular-atlas-v1.7.0-windows-x64.zip
#   out\youtube\cellular-atlas-v1.7.0-5min-gameplay-1080p30.mp4
#   out\youtube\verify_contact_sheet.jpg
param(
    [switch]$SkipReleaseBuild,
    [switch]$SkipVideo
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$RawDir = Join-Path $Root "out\itch_raw"
$ItchStoreDir = Join-Path $Root "store\itch"
$ItchShotsDir = Join-Path $ItchStoreDir "screenshots"
$YtStoreDir = Join-Path $Root "store\youtube"
$ItchOutDir = Join-Path $Root "out\itch"
$YtOutDir = Join-Path $Root "out\youtube"

New-Item -ItemType Directory -Force $RawDir, $ItchStoreDir, $ItchShotsDir, $YtStoreDir, $ItchOutDir, $YtOutDir | Out-Null

$Exe = Join-Path $Root "target\release\cyto-hearth.exe"
Push-Location $Root
try {
    if (-not $SkipReleaseBuild -or -not (Test-Path $Exe)) {
        Write-Host "==> Building release cyto-hearth.exe"
        & cargo build --release
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }
    }

    Write-Host "==> Rendering 1024x1024 hero cutouts + 10x 1920x1080 itch.io screenshots"
    & $Exe --itch-assets $RawDir
    if ($LASTEXITCODE -ne 0) { throw "cyto-hearth --itch-assets failed" }
}
finally {
    Pop-Location
}

Write-Host "==> Copying 10 screenshots into store\itch\screenshots\"
Get-ChildItem $ItchShotsDir -Filter "*.png" -ErrorAction SilentlyContinue | Remove-Item -Force
Get-ChildItem $RawDir -Filter "*.png" | Where-Object { $_.Name -match '^\d{2}-.*\.png$' } | ForEach-Object {
    Copy-Item $_.FullName (Join-Path $ItchShotsDir $_.Name) -Force
    Write-Host ("  store\itch\screenshots\{0}" -f $_.Name)
}

Add-Type -AssemblyName System.Drawing

function New-Canvas([int]$w, [int]$h) {
    $bmp = New-Object System.Drawing.Bitmap $w, $h, ([System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($bmp)
    $g.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
    $g.PixelOffsetMode = [System.Drawing.Drawing2D.PixelOffsetMode]::HighQuality
    $g.TextRenderingHint = [System.Drawing.Text.TextRenderingHint]::AntiAliasGridFit
    return @($bmp, $g)
}

function Add-RadialGlow($g, [float]$cx, [float]$cy, [float]$r, $centerColor) {
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddEllipse([float]($cx - $r), [float]($cy - $r), [float](2 * $r), [float](2 * $r))
    $brush = New-Object System.Drawing.Drawing2D.PathGradientBrush $path
    $brush.CenterPoint = New-Object System.Drawing.PointF $cx, $cy
    $brush.CenterColor = $centerColor
    $brush.SurroundColors = @([System.Drawing.Color]::FromArgb(0, 8, 13, 24))
    $g.FillEllipse($brush, [float]($cx - $r), [float]($cy - $r), [float](2 * $r), [float](2 * $r))
    $brush.Dispose()
    $path.Dispose()
}

function Add-BioBackdrop($g, [int]$w, [int]$h, [float]$cx, [float]$cy, [float]$r) {
    $g.Clear([System.Drawing.Color]::FromArgb(255, 8, 13, 24))
    Add-RadialGlow $g $cx $cy $r ([System.Drawing.Color]::FromArgb(255, 16, 78, 112))
}

function Crop-SoftCell([string]$srcPath, [double]$zoom = 0.90) {
    $src = [System.Drawing.Image]::FromFile($srcPath)
    $cw = [int]([Math]::Round($src.Width * $zoom))
    $ch = [int]([Math]::Round($src.Height * $zoom))
    $x0 = [int](($src.Width - $cw) / 2)
    $y0 = [int](($src.Height - $ch) / 2)
    $sq = New-Object System.Drawing.Bitmap $cw, $ch, ([System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($sq)
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
    $g.DrawImage($src, (New-Object System.Drawing.RectangleF 0, 0, $cw, $ch), (New-Object System.Drawing.RectangleF $x0, $y0, $cw, $ch), [System.Drawing.GraphicsUnit]::Pixel)
    $g.Dispose()
    $src.Dispose()

    for ($py = 0; $py -lt $sq.Height; $py++) {
        for ($px = 0; $px -lt $sq.Width; $px++) {
            $col = $sq.GetPixel($px, $py)
            $dx = ($px - $cw * 0.5) / ($cw * 0.48)
            $dy = ($py - $ch * 0.5) / ($ch * 0.48)
            $rad = [Math]::Sqrt($dx * $dx + $dy * $dy)
            $bgDist = [Math]::Abs($col.R - 8) + [Math]::Abs($col.G - 12) + [Math]::Abs($col.B - 20)
            $alpha = if ($rad -gt 1.0) { 0 }
                     elseif ($bgDist -lt 26 -and $rad -gt 0.72) {
                         [int]([Math]::Max(0, 255 * (1.0 - ($rad - 0.72) / 0.28)))
                     } elseif ($rad -gt 0.88) {
                         [int]([Math]::Max(0, 255 * (1.0 - ($rad - 0.88) / 0.12)))
                     } else { 255 }
            if ($alpha -lt 255) {
                $sq.SetPixel($px, $py, [System.Drawing.Color]::FromArgb($alpha, $col.R, $col.G, $col.B))
            }
        }
    }
    return $sq
}

function Draw-RoundedRect($g, $brush, $pen, [float]$x, [float]$y, [float]$w, [float]$h, [float]$r) {
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $d = 2 * $r
    $path.AddArc($x, $y, $d, $d, 180, 90)
    $path.AddArc($x + $w - $d, $y, $d, $d, 270, 90)
    $path.AddArc($x + $w - $d, $y + $h - $d, $d, $d, 0, 90)
    $path.AddArc($x, $y + $h - $d, $d, $d, 90, 90)
    $path.CloseFigure()
    if ($null -ne $brush) { $g.FillPath($brush, $path) }
    if ($null -ne $pen) { $g.DrawPath($pen, $path) }
    $path.Dispose()
}

function Draw-Pill($g, [string]$text, $font, $textBrush, $fillBrush, $strokePen, [float]$x, [float]$y, [float]$padX = 20, [float]$h = 46, [float]$radius = 12) {
    $sz = $g.MeasureString($text, $font)
    $pw = [float]([Math]::Ceiling($sz.Width) + $padX * 2)
    Draw-RoundedRect $g $fillBrush $strokePen $x $y $pw $h $radius
    $ty = [float]($y + ($h - $sz.Height) * 0.5 - 1)
    $g.DrawString($text, $font, $textBrush, [float]($x + $padX), $ty)
    return $pw
}

function Save-Png($bmp, [string]$path) {
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    Write-Host ("  {0}" -f $path.Replace("$Root\", ""))
}

Write-Host "==> Compositing itch.io featured covers, banner, and YouTube thumbnail"
$HeroAnimal = Crop-SoftCell (Join-Path $RawDir "hero_animal_1024.png") 0.96
$HeroCnido = Crop-SoftCell (Join-Path $RawDir "hero_cnidocyte_1024.png") 0.90
$HeroEmbryo = Crop-SoftCell (Join-Path $RawDir "hero_embryo_1024.png") 0.98

# Shared brushes/pens
$cyanBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 56, 189, 248))
$mintBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 52, 211, 153))
$darkText = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 6, 14, 26))
$mutedBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 206, 222, 240))
$pillFill = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(220, 14, 46, 74))
$pillStroke = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(190, 56, 189, 248)), 2.2
$mintFill = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(220, 12, 64, 54))
$mintStroke = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(190, 52, 211, 153)), 2.2

# 1. itch.io Featured Cover (render 1260x1000 HiDPI, downsample crisp 630x500)
$c = New-Canvas 1260 1000
Add-BioBackdrop $c[1] 1260 1000 840 620 620
Add-RadialGlow $c[1] 980 220 260 ([System.Drawing.Color]::FromArgb(165, 22, 110, 108))
$c[1].DrawImage($HeroAnimal, (New-Object System.Drawing.RectangleF 430, 210, 790, 790))
$c[1].DrawImage($HeroEmbryo, (New-Object System.Drawing.RectangleF 880, 46, 330, 330))

# Soft dark readability wash on left
$scrim = New-Object System.Drawing.Drawing2D.LinearGradientBrush (New-Object System.Drawing.PointF 0, 0), (New-Object System.Drawing.PointF 680, 0), ([System.Drawing.Color]::FromArgb(220, 6, 10, 20)), ([System.Drawing.Color]::FromArgb(0, 6, 10, 20))
$c[1].FillRectangle($scrim, 0, 0, 680, 1000)
$scrim.Dispose()

$fEye = New-Object System.Drawing.Font "Segoe UI", 28, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fH1 = New-Object System.Drawing.Font "Segoe UI", 104, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fH2 = New-Object System.Drawing.Font "Segoe UI", 110, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fSub = New-Object System.Drawing.Font "Segoe UI", 32, ([System.Drawing.FontStyle]::Regular), ([System.Drawing.GraphicsUnit]::Pixel)
$fPill = New-Object System.Drawing.Font "Segoe UI", 24, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)

$c[1].DrawString("CRV SCIENCE · SAFE-RUST 3D", $fEye, $cyanBrush, [float]62, [float]64)
$c[1].DrawString("Cellular", $fH1, [System.Drawing.Brushes]::White, [float]56, [float]104)
$c[1].DrawString("Atlas", $fH2, $cyanBrush, [float]56, [float]206)
$c[1].DrawString("32 Living 3D Cells", $fSub, $mutedBrush, [float]62, [float]342)
$c[1].DrawString("Embryo Cleavage & Stokes Lab", $fSub, $mutedBrush, [float]62, [float]384)

$px = [float]62
$pw = Draw-Pill $c[1] "32 Lineages" $fPill $cyanBrush $pillFill $pillStroke $px 464 20 50 14
$null = Draw-Pill $c[1] "Embryo 3D" $fPill $cyanBrush $pillFill $pillStroke ($px + $pw + 14) 464 20 50 14
$pw2 = Draw-Pill $c[1] "39 Organelles" $fPill $cyanBrush $pillFill $pillStroke $px 528 20 50 14
$null = Draw-Pill $c[1] "Free · Offline" $fPill $mintBrush $mintFill $mintStroke ($px + $pw2 + 14) 528 20 50 14

Save-Png $c[0] (Join-Path $ItchStoreDir "cover-1260x1000.png")

$c630 = New-Canvas 630 500
$c630[1].DrawImage($c[0], (New-Object System.Drawing.RectangleF 0, 0, 630, 500))
Save-Png $c630[0] (Join-Path $ItchStoreDir "cover-630x500.png")
$c630[1].Dispose(); $c630[0].Dispose()
$c[1].Dispose(); $c[0].Dispose()
$fEye.Dispose(); $fH1.Dispose(); $fH2.Dispose(); $fSub.Dispose(); $fPill.Dispose()

# 2. itch.io Project Header Banner (1920x480)
$c = New-Canvas 1920 480
Add-BioBackdrop $c[1] 1920 480 230 240 360
Add-RadialGlow $c[1] 1690 240 360 ([System.Drawing.Color]::FromArgb(240, 16, 92, 108))
$c[1].DrawImage($HeroAnimal, (New-Object System.Drawing.RectangleF 18, 22, 430, 430))
$c[1].DrawImage($HeroEmbryo, (New-Object System.Drawing.RectangleF 1472, 22, 430, 430))

$centerFmt = New-Object System.Drawing.StringFormat
$centerFmt.Alignment = [System.Drawing.StringAlignment]::Center

$fEye = New-Object System.Drawing.Font "Segoe UI", 19, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fH1 = New-Object System.Drawing.Font "Segoe UI", 56, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fSub = New-Object System.Drawing.Font "Segoe UI", 24, ([System.Drawing.FontStyle]::Regular), ([System.Drawing.GraphicsUnit]::Pixel)
$fPill = New-Object System.Drawing.Font "Segoe UI", 19, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)

$c[1].DrawString("CRV SCIENCE · OPEN-SOURCE 3D CELLULAR WORKSTATION", $fEye, $cyanBrush, [float]960, [float]80, $centerFmt)
$c[1].DrawString("Cellular Atlas (CytoHearth v1.7)", $fH1, [System.Drawing.Brushes]::White, [float]960, [float]116, $centerFmt)
$c[1].DrawString("32 Cell Lineages · 6 Embryo Cleavage Modes · 39 Organelles · Stokes Physics", $fSub, $mutedBrush, [float]960, [float]204, $centerFmt)

$bannerPills = @("Windows x64", "Linux / Android", "Offline SQLite", "GPL-3.0 Free")
$widths = @()
$totalW = 0
foreach ($bp in $bannerPills) {
    $sz = $c[1].MeasureString($bp, $fPill)
    $wPill = [float]([Math]::Ceiling($sz.Width) + 36)
    $widths += $wPill
    $totalW += $wPill
}
$totalW += 14 * ($bannerPills.Count - 1)
$px = [float](960 - $totalW / 2)
for ($i = 0; $i -lt $bannerPills.Count; $i++) {
    $isMint = ($i -eq $bannerPills.Count - 1)
    $tb = if ($isMint) { $mintBrush } else { $cyanBrush }
    $fb = if ($isMint) { $mintFill } else { $pillFill }
    $sp = if ($isMint) { $mintStroke } else { $pillStroke }
    $null = Draw-Pill $c[1] $bannerPills[$i] $fPill $tb $fb $sp $px 294 18 46 12
    $px += $widths[$i] + 14
}

Save-Png $c[0] (Join-Path $ItchStoreDir "banner-1920x480.png")
$c[1].Dispose(); $c[0].Dispose(); $centerFmt.Dispose()
$fEye.Dispose(); $fH1.Dispose(); $fSub.Dispose(); $fPill.Dispose()

# 3. YouTube Thumbnail (1280x720)
$c = New-Canvas 1280 720
Add-BioBackdrop $c[1] 1280 720 930 390 540
Add-RadialGlow $c[1] 1090 155 240 ([System.Drawing.Color]::FromArgb(180, 18, 120, 102))
$c[1].DrawImage($HeroCnido, (New-Object System.Drawing.RectangleF 585, 25, 675, 675))

# Top-right Embryo preview card inset
$cardFill = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(225, 10, 18, 34))
$cardStroke = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(220, 56, 189, 248)), 2.5
Draw-RoundedRect $c[1] $cardFill $cardStroke 980 28 268 232 18
$c[1].DrawImage($HeroEmbryo, (New-Object System.Drawing.RectangleF 1018, 36, 192, 192))
$fMini = New-Object System.Drawing.Font "Segoe UI", 18, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$centerFmt2 = New-Object System.Drawing.StringFormat
$centerFmt2.Alignment = [System.Drawing.StringAlignment]::Center
$c[1].DrawString("6 EMBRYO MODES", $fMini, $cyanBrush, [float]1114, [float]226, $centerFmt2)
$cardFill.Dispose(); $cardStroke.Dispose(); $fMini.Dispose(); $centerFmt2.Dispose()

# Left dark gradient scrim for bold thumbnail text legibility
$scrimYt = New-Object System.Drawing.Drawing2D.LinearGradientBrush (New-Object System.Drawing.PointF 0, 0), (New-Object System.Drawing.PointF 720, 0), ([System.Drawing.Color]::FromArgb(235, 6, 10, 20)), ([System.Drawing.Color]::FromArgb(0, 6, 10, 20))
$c[1].FillRectangle($scrimYt, 0, 0, 720, 720)
$scrimYt.Dispose()

$fBadge = New-Object System.Drawing.Font "Segoe UI", 24, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fH1 = New-Object System.Drawing.Font "Segoe UI", 96, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fH2 = New-Object System.Drawing.Font "Segoe UI", 98, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fSub = New-Object System.Drawing.Font "Segoe UI", 34, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fPill = New-Object System.Drawing.Font "Segoe UI", 23, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)

$null = Draw-Pill $c[1] "5-MIN 1080p GAMEPLAY TOUR" $fBadge $darkText $cyanBrush $null 54 54 22 48 12
$c[1].DrawString("CELLULAR", $fH1, [System.Drawing.Brushes]::White, [float]48, [float]130)
$c[1].DrawString("ATLAS 3D", $fH2, $cyanBrush, [float]48, [float]226)
$c[1].DrawString("32 Living Cells &", $fSub, $mutedBrush, [float]54, [float]366)
$c[1].DrawString("Embryo Cleavage in Rust", $fSub, $mutedBrush, [float]54, [float]410)

$pwA = Draw-Pill $c[1] "FREE · OFFLINE" $fPill $mintBrush $mintFill $mintStroke 54 584 22 52 14
$null = Draw-Pill $c[1] "SAFE RUST · WGPU" $fPill $cyanBrush $pillFill $pillStroke (54 + $pwA + 16) 584 22 52 14

Save-Png $c[0] (Join-Path $YtStoreDir "youtube-thumbnail-1280x720.png")
$c[1].Dispose(); $c[0].Dispose()
$fBadge.Dispose(); $fH1.Dispose(); $fH2.Dispose(); $fSub.Dispose(); $fPill.Dispose()

$HeroAnimal.Dispose(); $HeroCnido.Dispose(); $HeroEmbryo.Dispose()
$cyanBrush.Dispose(); $mintBrush.Dispose(); $darkText.Dispose(); $mutedBrush.Dispose()
$pillFill.Dispose(); $pillStroke.Dispose(); $mintFill.Dispose(); $mintStroke.Dispose()

# 4. Package itch.io Windows x64 portable ZIP
Write-Host "==> Packaging itch.io Windows portable ZIP"
$StageZip = Join-Path $Root "out\itch\_zip_stage"
if (Test-Path $StageZip) { Remove-Item -Recurse -Force $StageZip }
New-Item -ItemType Directory -Force $StageZip | Out-Null
Copy-Item $Exe (Join-Path $StageZip "Cellular-Atlas.exe") -Force
Copy-Item (Join-Path $Root "README.md") (Join-Path $StageZip "README.md") -Force
Copy-Item (Join-Path $Root "LICENSE") (Join-Path $StageZip "LICENSE") -Force
Copy-Item (Join-Path $Root "CITATION.cff") (Join-Path $StageZip "CITATION.cff") -Force

$ItchZip = Join-Path $ItchOutDir "crvscience-cellular-atlas-v1.7.0-windows-x64.zip"
if (Test-Path $ItchZip) { Remove-Item -Force $ItchZip }
Compress-Archive -Path (Join-Path $StageZip "*") -DestinationPath $ItchZip -Force
Remove-Item -Recurse -Force $StageZip
Write-Host ("  out\itch\crvscience-cellular-atlas-v1.7.0-windows-x64.zip ({0:N2} MB)" -f ((Get-Item $ItchZip).Length / 1MB))

if (-not $SkipVideo) {
    $SilentMp4 = Join-Path $YtOutDir "cellular-atlas-v1.7.0-5min-gameplay-silent.mp4"
    $FinalMp4 = Join-Path $YtOutDir "cellular-atlas-v1.7.0-5min-gameplay-1080p30.mp4"
    $ContactJpg = Join-Path $YtOutDir "verify_contact_sheet.jpg"

    Write-Host "==> Recording 5-minute (300s) 1080p30 hardware WGPU gameplay video"
    & $Exe --record-gameplay-mp4 $SilentMp4 --gameplay-seconds 300
    if ($LASTEXITCODE -ne 0) { throw "cyto-hearth --record-gameplay-mp4 failed" }

    Write-Host "==> Synthesizing gentle ambient scientific soundtrack & muxing final YouTube MP4"
    $AevalExpr = "aevalsrc=(0.75+0.25*sin(2*PI*0.07*t))*(0.055*sin(2*PI*130.81*t)+0.045*sin(2*PI*196.00*t)+0.04*sin(2*PI*246.94*t)+0.03*sin(2*PI*329.63*t))|(0.75+0.25*sin(2*PI*0.07*t+0.6))*(0.055*sin(2*PI*130.95*t)+0.045*sin(2*PI*196.22*t)+0.04*sin(2*PI*246.70*t)+0.03*sin(2*PI*329.90*t)):c=stereo:s=48000:d=300,lowpass=f=850,afade=t=in:st=0:d=2.5,afade=t=out:st=295.5:d=4.5,volume=0.85[aout]"
    & ffmpeg -y -loglevel warning -i $SilentMp4 -filter_complex $AevalExpr -map 0:v -map "[aout]" -c:v copy -c:a aac -b:a 192k -movflags +faststart -shortest $FinalMp4
    if ($LASTEXITCODE -ne 0) { throw "ffmpeg audio mux failed" }
    Remove-Item $SilentMp4 -Force

    Write-Host "==> Generating 3x3 QA contact sheet"
    & ffmpeg -y -loglevel warning -i $FinalMp4 -vf "fps=1/33,scale=640:360,tile=3x3" -frames:v 1 -update 1 -q:v 3 $ContactJpg
    if ($LASTEXITCODE -ne 0) { throw "ffmpeg contact sheet failed" }
}

Write-Host "==> itch.io & YouTube release preparation complete."
