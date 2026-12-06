# Play Store graphics, adaptive launcher icons, and 16:9 screenshots for CRV Science Cell Atlas.
# Modeled after crvscience-sim/tools/make_app_art.ps1 using the live WGPU 3D renderer:
#   store\graphics\icon-512.png                          Play Store icon (512 x 512)
#   store\graphics\feature-graphic-1024x500.png          Play Store feature graphic (1024 x 500)
#   android\res\mipmap-xxxhdpi\ic_launcher.png           Launcher icon before Android 8 (192 x 192)
#   android\res\mipmap-xxxhdpi\ic_launcher_foreground.png / _background.png (432 x 432)
#   store\screenshots\{phone,tablet,desktop}\*.jpg       1920 x 1080 (16:9) Store screenshots
#   out\android\crv-science-cell-atlas-1.7.0-screenshots.zip  Complete Android Phone + Tablet upload bundle
param(
    [switch]$SkipReleaseBuild
)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Tmp = Join-Path $Root "out\store_art"
New-Item -ItemType Directory -Force $Tmp | Out-Null
New-Item -ItemType Directory -Force (Join-Path $Root "store\graphics") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $Root "store\screenshots\phone") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $Root "store\screenshots\tablet") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $Root "store\screenshots\desktop") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $Root "android\res\mipmap-xxxhdpi") | Out-Null

Push-Location $Root
try {
    $Exe = Join-Path $Root "target\release\cyto-hearth.exe"
    if (-not $SkipReleaseBuild -or -not (Test-Path $Exe)) {
        Write-Host "==> Building release cyto-hearth.exe"
        & cargo build --release
        if ($LASTEXITCODE -ne 0) { throw "cargo build --release failed" }
    }
    Write-Host "==> Rendering hardware WGPU 3D raw assets"
    & $Exe --play-store-assets $Tmp
    if ($LASTEXITCODE -ne 0) { throw "cyto-hearth --play-store-assets failed" }
}
finally {
    Pop-Location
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

function Add-BioBackdrop($g, [int]$w, [int]$h, [float]$cx, [float]$cy, [float]$r) {
    $g.Clear([System.Drawing.Color]::FromArgb(255, 8, 13, 24))
    $path = New-Object System.Drawing.Drawing2D.GraphicsPath
    $path.AddEllipse([float]($cx - $r), [float]($cy - $r), [float](2 * $r), [float](2 * $r))
    $brush = New-Object System.Drawing.Drawing2D.PathGradientBrush $path
    $brush.CenterPoint = New-Object System.Drawing.PointF $cx, $cy
    $brush.CenterColor = [System.Drawing.Color]::FromArgb(255, 18, 86, 118)
    $brush.SurroundColors = @([System.Drawing.Color]::FromArgb(0, 8, 13, 24))
    $g.FillEllipse($brush, [float]($cx - $r), [float]($cy - $r), [float](2 * $r), [float](2 * $r))
    $brush.Dispose()
    $path.Dispose()
}

function Crop-SquareCell($srcPath, [string]$cacheKey, [double]$zoom = 0.72) {
    $src = [System.Drawing.Image]::FromFile($srcPath)
    $cw = [int]([Math]::Round($src.Width * $zoom))
    $ch = [int]([Math]::Round($src.Height * $zoom))
    $x0 = [int](($src.Width - $cw) / 2)
    $y0 = [int](($src.Height - $ch) / 2)
    $sq = New-Object System.Drawing.Bitmap $cw, $ch, ([System.Drawing.Imaging.PixelFormat]::Format32bppArgb)
    $g = [System.Drawing.Graphics]::FromImage($sq)
    $g.InterpolationMode = [System.Drawing.Drawing2D.InterpolationMode]::HighQualityBicubic
    $dstRect = New-Object System.Drawing.RectangleF 0, 0, $cw, $ch
    $srcRect = New-Object System.Drawing.RectangleF $x0, $y0, $cw, $ch
    $g.DrawImage($src, $dstRect, $srcRect, [System.Drawing.GraphicsUnit]::Pixel)
    $g.Dispose()
    $src.Dispose()

    # Circular soft-edge fade around the cell render background (#080D18 -> transparent)
    for ($py = 0; $py -lt $sq.Height; $py++) {
        for ($px = 0; $px -lt $sq.Width; $px++) {
            $col = $sq.GetPixel($px, $py)
            $dx = ($px - $cw * 0.5) / ($cw * 0.48)
            $dy = ($py - $ch * 0.5) / ($ch * 0.48)
            $rad = [Math]::Sqrt($dx * $dx + $dy * $dy)
            $bgDist = [Math]::Abs($col.R - 8) + [Math]::Abs($col.G - 13) + [Math]::Abs($col.B - 24)
            $alpha = if ($rad -gt 1.0) { 0 }
                     elseif ($bgDist -lt 26 -and $rad -gt 0.78) {
                         [int]([Math]::Max(0, 255 * (1.0 - ($rad - 0.78) / 0.22)))
                     } elseif ($rad -gt 0.90) {
                         [int]([Math]::Max(0, 255 * (1.0 - ($rad - 0.90) / 0.10)))
                     } else { 255 }
            if ($alpha -lt 255) {
                $sq.SetPixel($px, $py, [System.Drawing.Color]::FromArgb($alpha, $col.R, $col.G, $col.B))
            }
        }
    }
    return $sq
}

function Save-Png($bmp, [string]$path) {
    $bmp.Save($path, [System.Drawing.Imaging.ImageFormat]::Png)
    Write-Host ("  {0}" -f $path.Replace("$Root\", ""))
}

function Save-Jpg($bmp, [string]$path, [long]$quality = 92) {
    $codec = [System.Drawing.Imaging.ImageCodecInfo]::GetImageEncoders() |
        Where-Object { $_.MimeType -eq "image/jpeg" } | Select-Object -First 1
    $ep = New-Object System.Drawing.Imaging.EncoderParameters 1
    $ep.Param[0] = New-Object System.Drawing.Imaging.EncoderParameter ([System.Drawing.Imaging.Encoder]::Quality), $quality
    $bmp.Save($path, $codec, $ep)
    $ep.Dispose()
    Write-Host ("  {0}" -f $path.Replace("$Root\", ""))
}

Write-Host "==> Compositing app icons & feature graphic"
# Keep 94% of icon_cell_1024 so the entire outer plasma membrane remains intact inside the frame
$IconCell = Crop-SquareCell (Join-Path $Tmp "icon_cell_1024.png") "icon" 0.94
$FeatCell = Crop-SquareCell (Join-Path $Tmp "feature_cell_1024.png") "feat" 0.80

# 1. Play Store 512x512 icon (just one intact 3D cell on bio-navy radial backdrop — no outer ring)
$c = New-Canvas 512 512
Add-BioBackdrop $c[1] 512 512 256 256 340
$c[1].DrawImage($IconCell, (New-Object System.Drawing.RectangleF 36, 36, 440, 440))
Save-Png $c[0] (Join-Path $Root "store\graphics\icon-512.png")
$c[1].Dispose(); $c[0].Dispose()

# 2. Adaptive launcher icon layers (432x432 xxxhdpi; keep cell strictly inside 66% safe zone)
$Res = Join-Path $Root "android\res\mipmap-xxxhdpi"
$c = New-Canvas 432 432
Add-BioBackdrop $c[1] 432 432 216 216 290
Save-Png $c[0] (Join-Path $Res "ic_launcher_background.png")
$c[1].Dispose(); $c[0].Dispose()

$c = New-Canvas 432 432
$c[1].Clear([System.Drawing.Color]::Transparent)
$c[1].DrawImage($IconCell, (New-Object System.Drawing.RectangleF 74, 74, 284, 284))
Save-Png $c[0] (Join-Path $Res "ic_launcher_foreground.png")
$c[1].Dispose(); $c[0].Dispose()

# 3. Legacy rounded-square launcher icon (192x192)
$c = New-Canvas 192 192
$c[1].Clear([System.Drawing.Color]::Transparent)
$clip = New-Object System.Drawing.Drawing2D.GraphicsPath
$rad = 36
$clip.AddArc(0, 0, 2 * $rad, 2 * $rad, 180, 90)
$clip.AddArc(192 - 2 * $rad, 0, 2 * $rad, 2 * $rad, 270, 90)
$clip.AddArc(192 - 2 * $rad, 192 - 2 * $rad, 2 * $rad, 2 * $rad, 0, 90)
$clip.AddArc(0, 192 - 2 * $rad, 2 * $rad, 2 * $rad, 90, 90)
$clip.CloseFigure()
$c[1].SetClip($clip)
Add-BioBackdrop $c[1] 192 192 96 96 135
$c[1].DrawImage($IconCell, (New-Object System.Drawing.RectangleF 16, 16, 160, 160))
Save-Png $c[0] (Join-Path $Res "ic_launcher.png")
$c[1].Dispose(); $c[0].Dispose(); $clip.Dispose()

# 4. Feature graphic (1024x500)
$c = New-Canvas 1024 500
Add-BioBackdrop $c[1] 1024 500 770 250 430
$c[1].DrawImage($FeatCell, (New-Object System.Drawing.RectangleF 535, 0, 485, 485))
$fEyebrow = New-Object System.Drawing.Font "Segoe UI", 16, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fTitle = New-Object System.Drawing.Font "Segoe UI", 50, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fSub = New-Object System.Drawing.Font "Segoe UI", 52, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$fBody = New-Object System.Drawing.Font "Segoe UI", 20, ([System.Drawing.FontStyle]::Regular), ([System.Drawing.GraphicsUnit]::Pixel)
$fPill = New-Object System.Drawing.Font "Segoe UI", 15, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
$cyanBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 56, 189, 248))
$mutedBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 196, 214, 232))
$pillFill = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(215, 14, 46, 74))
$pillStroke = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(180, 56, 189, 248)), 1.5

$c[1].DrawString("CRV SCIENCE · OFFLINE 3D BIOLOGY", $fEyebrow, $cyanBrush, [float]54, [float]76)
$c[1].DrawString("CRV Science", $fTitle, [System.Drawing.Brushes]::White, [float]52, [float]104)
$c[1].DrawString("Cell Atlas", $fSub, $cyanBrush, [float]52, [float]162)
$c[1].DrawString("15 Cell Lineages · 39 Organelles · Stokes Physics", $fBody, $mutedBrush, [float]54, [float]236)

$pills = @("15 Lineages", "Tissue Env", "3D Codex", "17 Labs · 36 Quiz")
$px = 54
foreach ($p in $pills) {
    $sz = $c[1].MeasureString($p, $fPill)
    $pw = [float]($sz.Width + 22)
    $rect = New-Object System.Drawing.RectangleF $px, 286, $pw, 34
    $c[1].FillRectangle($pillFill, $rect)
    $c[1].DrawRectangle($pillStroke, $px, 286, $pw, 34)
    $c[1].DrawString($p, $fPill, $cyanBrush, [float]($px + 11), [float]293)
    $px += [int]($pw + 10)
}

Save-Png $c[0] (Join-Path $Root "store\graphics\feature-graphic-1024x500.png")
$c[1].Dispose(); $c[0].Dispose(); $fEyebrow.Dispose(); $fTitle.Dispose(); $fSub.Dispose(); $fBody.Dispose(); $fPill.Dispose()
$cyanBrush.Dispose(); $mutedBrush.Dispose(); $pillFill.Dispose(); $pillStroke.Dispose()
$IconCell.Dispose(); $FeatCell.Dispose()

function Render-StoreScreenshot([string]$rawFile, [string]$outFile, [string]$title, [string]$subtitle, [string]$badge, [bool]$cleanDesktop = $false) {
    $rawPath = Join-Path $Tmp $rawFile
    $src = [System.Drawing.Image]::FromFile($rawPath)
    $c = New-Canvas 1920 1080
    $c[1].DrawImage($src, (New-Object System.Drawing.RectangleF 0, 0, 1920, 1080))
    $src.Dispose()

    if (-not $cleanDesktop) {
        # Top scrim
        $topGrad = New-Object System.Drawing.Drawing2D.LinearGradientBrush (New-Object System.Drawing.PointF 0, 0), (New-Object System.Drawing.PointF 0, 195), ([System.Drawing.Color]::FromArgb(225, 6, 10, 20)), ([System.Drawing.Color]::FromArgb(0, 6, 10, 20))
        $c[1].FillRectangle($topGrad, 0, 0, 1920, 195)
        $topGrad.Dispose()

        # Bottom scrim
        $botGrad = New-Object System.Drawing.Drawing2D.LinearGradientBrush (New-Object System.Drawing.PointF 0, 910), (New-Object System.Drawing.PointF 0, 1080), ([System.Drawing.Color]::FromArgb(0, 6, 10, 20)), ([System.Drawing.Color]::FromArgb(230, 6, 10, 20))
        $c[1].FillRectangle($botGrad, 0, 910, 1920, 170)
        $botGrad.Dispose()

        $fH1 = New-Object System.Drawing.Font "Segoe UI", 42, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
        $fH2 = New-Object System.Drawing.Font "Segoe UI", 24, ([System.Drawing.FontStyle]::Regular), ([System.Drawing.GraphicsUnit]::Pixel)
        $fTag = New-Object System.Drawing.Font "Segoe UI", 18, ([System.Drawing.FontStyle]::Bold), ([System.Drawing.GraphicsUnit]::Pixel)
        $cBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 56, 189, 248))
        $subBrush = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(255, 212, 224, 240))
        $pillBg = New-Object System.Drawing.SolidBrush ([System.Drawing.Color]::FromArgb(215, 14, 42, 68))
        $pillPen = New-Object System.Drawing.Pen ([System.Drawing.Color]::FromArgb(195, 56, 189, 248)), 2.0

        $c[1].DrawString($title, $fH1, [System.Drawing.Brushes]::White, [float]54, [float]32)
        $c[1].DrawString($subtitle, $fH2, $subBrush, [float]56, [float]90)

        $tagText = "CRV Science Cell Atlas v1.7  |  $badge"
        $ts = $c[1].MeasureString($tagText, $fTag)
        $pw = [float]([Math]::Ceiling($ts.Width) + 28)
        $bx = [float](1866 - $pw)
        $c[1].FillRectangle($pillBg, $bx, [float]42, $pw, [float]42)
        $c[1].DrawRectangle($pillPen, $bx, [float]42, $pw, [float]42)
        $c[1].DrawString($tagText, $fTag, $cBrush, [float]($bx + 14), [float]49)

        $fH1.Dispose(); $fH2.Dispose(); $fTag.Dispose()
        $cBrush.Dispose(); $subBrush.Dispose(); $pillBg.Dispose(); $pillPen.Dispose()
    }

    Save-Jpg $c[0] $outFile 92
    $c[1].Dispose(); $c[0].Dispose()
}

# Remove stale screenshot files before generating the v1.7.0 sets
foreach ($dir in @("store\screenshots\phone", "store\screenshots\tablet", "store\screenshots\desktop")) {
    Get-ChildItem (Join-Path $Root $dir) -Filter "*.jpg" -ErrorAction SilentlyContinue | Remove-Item -Force
}

Write-Host "==> Generating Phone screenshots (8 x 1920x1080)"
$phoneSpecs = @(
    @("raw_01_animal_cutaway.png", "01-animal-cell-cutaway.jpg", "3D Animal Cell Cutaway & Radial Atlas", "15 living eukaryotic & blood lineages · 39 organelles · Stokes physics", "CELL CODEX"),
    @("raw_02_cnidocyte_fire.png", "02-cnidocyte-harpoon.jpg", "Stinging Cnidocyte: 150-Bar Harpoon", "Tap the on-screen fire button for <700 ns minicollagen discharge", "CNIDOCYTE"),
    @("raw_03_neuron_env.png", "03-neuron-glia-environment.jpg", "Neuron & Glial Tissue Environment", "Explore oligodendrocyte myelin, reactive astrocytes & growth cones", "TISSUE ENV"),
    @("raw_04_immune_nk_synapse.png", "04-immune-nk-synapse.jpg", "15-Node Immune Tree & NK Synapse", "Differentiate stem progenitors on-screen down myeloid & lymphoid trees", "IMMUNE TREE"),
    @("raw_05_enterocyte_env.png", "05-enterocyte-tissue-sheet.jpg", "Intestinal Enterocyte 3-Cell Sheet", "Continuous brushing microvilli border & luminal nutrient flow", "EPITHELIUM"),
    @("raw_07_erythrocyte_env.png", "06-erythrocyte-capillary.jpg", "Red Blood Cell Capillary Environment", "Biconcave erythrocyte spectrin elasticity & hemoglobin rheology", "HEMATOLOGY"),
    @("raw_08_final_cytokinesis.png", "07-final-cytokinesis.jpg", "Complete Mitosis to 2 Daughter Cells", "Step from G1 interphase through full abscission & organelle partitioning", "2-CELL SPLIT"),
    @("raw_10_confocal_metaphase.png", "08-confocal-fluorescence.jpg", "Confocal, Cryo-EM & Z-Slice Modes", "3 microscopy stains, Guided Tour, 17 Guided Labs & 36 quiz items", "CONFOCAL")
)
foreach ($s in $phoneSpecs) {
    Render-StoreScreenshot $s[0] (Join-Path $Root "store\screenshots\phone\$($s[1])") $s[2] $s[3] $s[4] $false
}

Write-Host "==> Generating Tablet screenshots (8 x 1920x1080 for 7-in & 10-in Tablets)"
$tabletSpecs = @(
    @("raw_01_animal_cutaway.png", "01-atlas-workbench.jpg", "Radial Cell Atlas Workbench in 3D", "Two-ring Cell Atlas & Tools radials across all 15 lineages offline", "TABLET ATLAS"),
    @("raw_03_neuron_env.png", "02-neuron-tissue-env.jpg", "Direct Tissue Environments ('Env')", "Neuron + glia, bone osteon lacunae, capillary RBCs & epithelial sheets", "TISSUE ENV"),
    @("raw_02_cnidocyte_fire.png", "03-cnidocyte-biomechanics.jpg", "Explosive Cnidocyte Harpoon & Tour", "8-step interactive Guided Tour, Cell Codex & 150-bar discharge physics", "BIOMECHANICS"),
    @("raw_04_immune_nk_synapse.png", "04-immune-differentiation.jpg", "Hematopoietic Immune Tree & NK Target", "Step-by-step lineage maturation & cytotoxic synapse polarization", "IMMUNOLOGY"),
    @("raw_06_alveolar_env.png", "05-alveolar-cluster.jpg", "Alveolar Pneumocyte Gas Cluster", "Surfactant lamellar bodies at the multicellular blood-air barrier", "PULMONARY"),
    @("raw_07_erythrocyte_env.png", "06-erythrocyte-flow.jpg", "Erythrocyte & Capillary Shear Flow", "Explore Red Blood Cell morphology, spectrin cortex & 17 Guided Labs", "ERYTHROCYTE"),
    @("raw_08_final_cytokinesis.png", "07-complete-cytokinesis.jpg", "Full Abscission: Two Daughter Cells", "Track spindle checkpoint arrest, cleavage furrow & clean 2-cell split", "FINAL SPLIT"),
    @("raw_09_plant_vacuole.png", "08-plant-chloroplasts.jpg", "Plant, Yeast, Amoeba & 36-Item Quiz", "Zero ads, zero tracking, SQLite save slots & CSV/Markdown lab exports", "OFFLINE LAB")
)
foreach ($s in $tabletSpecs) {
    Render-StoreScreenshot $s[0] (Join-Path $Root "store\screenshots\tablet\$($s[1])") $s[2] $s[3] $s[4] $false
}

Write-Host "==> Generating Desktop screenshots (4 x 1920x1080)"
$desktopSpecs = @(
    @("raw_01_animal_cutaway.png", "01-animal-cutaway.jpg"),
    @("raw_05_enterocyte_env.png", "02-enterocyte-env.jpg"),
    @("raw_08_final_cytokinesis.png", "03-final-cytokinesis.jpg"),
    @("raw_10_confocal_metaphase.png", "04-confocal-metaphase.jpg")
)
foreach ($s in $desktopSpecs) {
    Render-StoreScreenshot $s[0] (Join-Path $Root "store\screenshots\desktop\$($s[1])") "" "" "" $true
}

Write-Host "==> Packaging Google Play upload bundle (graphics + phone + tablet-7in + tablet-10in + desktop)"
$PkgDir = Join-Path $Root "out\android\play-store-screenshots"
if (Test-Path $PkgDir) { Remove-Item -Recurse -Force $PkgDir }
New-Item -ItemType Directory -Force (Join-Path $PkgDir "graphics") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $PkgDir "phone") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $PkgDir "tablet-7in") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $PkgDir "tablet-10in") | Out-Null
New-Item -ItemType Directory -Force (Join-Path $PkgDir "desktop") | Out-Null

Copy-Item (Join-Path $Root "store\graphics\icon-512.png") (Join-Path $PkgDir "graphics\icon-512.png") -Force
Copy-Item (Join-Path $Root "store\graphics\feature-graphic-1024x500.png") (Join-Path $PkgDir "graphics\feature-graphic-1024x500.png") -Force
Copy-Item (Join-Path $Root "store\screenshots\phone\*.jpg") (Join-Path $PkgDir "phone\") -Force
Copy-Item (Join-Path $Root "store\screenshots\tablet\*.jpg") (Join-Path $PkgDir "tablet-7in\") -Force
Copy-Item (Join-Path $Root "store\screenshots\tablet\*.jpg") (Join-Path $PkgDir "tablet-10in\") -Force
Copy-Item (Join-Path $Root "store\screenshots\desktop\*.jpg") (Join-Path $PkgDir "desktop\") -Force

@"
CRV Science Cell Atlas v1.7.0 — Google Play Store Asset Package
================================================================
- graphics/icon-512.png                  : Play Store app icon (512 x 512 PNG)
- graphics/feature-graphic-1024x500.png  : Play Store feature graphic (1024 x 500 PNG)
- phone/*.jpg                            : 8 Phone screenshots (1920 x 1080, 16:9 landscape)
- tablet-7in/*.jpg                       : 8 7-inch Tablet screenshots (1920 x 1080, 16:9 landscape)
- tablet-10in/*.jpg                      : 8 10-inch Tablet screenshots (1920 x 1080, 16:9 landscape)
- desktop/*.jpg                          : 4 Chromebook / Desktop screenshots (1920 x 1080, 16:9)
"@ | Set-Content -Encoding UTF8 (Join-Path $PkgDir "README.txt")

$ZipPath = Join-Path $Root "out\android\crv-science-cell-atlas-1.7.0-screenshots.zip"
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Compress-Archive -Path (Join-Path $PkgDir "*") -DestinationPath $ZipPath -Force
Write-Host "  out\android\play-store-screenshots\ + crv-science-cell-atlas-1.7.0-screenshots.zip"
Write-Host "==> Play Store graphics & screenshots complete."
