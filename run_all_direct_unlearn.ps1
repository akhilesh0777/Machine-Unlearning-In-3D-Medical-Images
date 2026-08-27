# ============================================================
# Run ALL 7 direct Med3D unlearning strategies + test each
# ============================================================
# Usage:  .\run_all_direct_unlearn.ps1
# Each method trains for 20 epochs, saves checkpoints, then tests.
# Results are saved to MedicalNet\outputs\
# ============================================================

$ErrorActionPreference = "Continue"
$BASE_DIR = "C:\Users\akhil\Desktop\MedicalNet"
$CKPT = "$BASE_DIR\trails\models\resnet_50_epoch_110_batch_0.pth.tar"
$EPOCHS = 20
$SAVE_INT = 5
$LR = 0.0001

Write-Host "`n=============================================="
Write-Host "  Running ALL 7 Direct Unlearning Methods"
Write-Host "  Base checkpoint: $CKPT"
Write-Host "  Epochs: $EPOCHS  LR: $LR"
Write-Host "==============================================`n"

# ---------- Methods that do NOT need a teacher ----------
$simple_methods = @(
    @{ name="retain_label";    alpha=0.5 },
    @{ name="noisy_label";     alpha=0.5 },
    @{ name="random_encoder";  alpha=0.5 },
    @{ name="max_loss";        alpha=0.5 }
)

# ---------- Methods that need a teacher model ----------
$teacher_methods = @(
    @{ name="fix_decoder";     alpha=0.5 },
    @{ name="learn_others";    alpha=0.5 },
    @{ name="learn_others";    alpha=1.0 },
    @{ name="learn_noise";     alpha=1.0 }
)

$all_methods = $simple_methods + $teacher_methods

foreach ($m in $all_methods) {
    $method = $m.name
    $alpha  = $m.alpha

    Write-Host "`n>>> TRAINING: $method (alpha=$alpha) <<<"
    python "$BASE_DIR\unlearn_med3d_all.py" `
        --method $method `
        --forget_alpha $alpha `
        --n_epochs $EPOCHS `
        --save_interval $SAVE_INT `
        --unlearn_lr $LR `
        --ckpt $CKPT

    # Find the latest checkpoint for this method
    $epoch = $EPOCHS - 1
    $ckpt_test = "$BASE_DIR\trails\models\resnet_50_${method}_epoch_${epoch}.pth.tar"

    if (Test-Path $ckpt_test) {
        Write-Host ">>> TESTING: $method (alpha=$alpha) <<<"
        python "$BASE_DIR\test_unlearn_med3d_all.py" --ckpt $ckpt_test
    } else {
        Write-Host "  [WARN] Checkpoint not found: $ckpt_test"
    }
}

Write-Host "`n=============================================="
Write-Host "  ALL METHODS COMPLETE"
Write-Host "  Results saved in: $BASE_DIR\outputs\"
Write-Host "==============================================`n"
