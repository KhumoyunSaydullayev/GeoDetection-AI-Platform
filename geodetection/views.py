"""
geodetection/views.py — Change Detection Web Application
Updated with: authentication, premium checks, profile, analysis history
"""
import os, io, json, base64, zipfile, uuid
import numpy as np
from django.shortcuts import render, redirect
from django.http import HttpResponse, JsonResponse
from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.contrib import messages
from django.utils import timezone

from .models import CustomUser, AnalysisHistory, BalanceTopUp
from .forms import TopUpForm

import rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import ListedColormap
from matplotlib import gridspec

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# NORMALIZATION & RGB
# ==========================================
def safe_normalize(img):
    img = np.array(img, dtype=np.float32)
    img = np.nan_to_num(img, nan=0.0, posinf=1.0, neginf=0.0)
    img = np.clip(img, 0, 10000)
    for i in range(img.shape[-1]):
        band = img[:, :, i]
        if band.max() <= 0: continue
        valid = band[band > 0]
        p2, p98 = (np.percentile(valid, 2), np.percentile(valid, 98)) if len(valid) > 100 else (0, band.max())
        band = (band - p2) / (p98 - p2 + 1e-8) if p98 > p2 else band / (band.max() + 1e-8)
        img[:, :, i] = np.clip(band, 0, 1)
    return img.astype(np.float32)

def bands_to_rgb(bands_hwc, percentile_stretch=True):
    r, g, b = bands_hwc[:,:,2], bands_hwc[:,:,1], bands_hwc[:,:,0]
    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    if percentile_stretch:
        for i in range(3):
            ch = rgb[:,:,i]; valid = ch[ch > 0]
            if len(valid) > 10:
                lo, hi = np.percentile(valid, 2), np.percentile(valid, 98)
                if hi > lo: ch = (ch - lo) / (hi - lo)
            rgb[:,:,i] = ch
    return np.clip(rgb, 0, 1)

# ==========================================
# MODEL ARCHITECTURE (Train.py dan aynan bir xil)
# ==========================================
class CBAM(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        mid = max(channels // reduction, 4)
        self.channel_att = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(channels, mid, 1), nn.ReLU(True), nn.Conv2d(mid, channels, 1))
        self.channel_att_max = nn.Sequential(nn.AdaptiveMaxPool2d(1), nn.Conv2d(channels, mid, 1), nn.ReLU(True), nn.Conv2d(mid, channels, 1))
        self.spatial_att = nn.Sequential(nn.Conv2d(2, 1, 7, padding=3), nn.Sigmoid())
    def forward(self, x):
        ca = torch.sigmoid(self.channel_att(x) + self.channel_att_max(x)); x = x * ca
        x = x * self.spatial_att(torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], 1))
        return x

class ResidualConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0, use_cbam=True):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(True), nn.Dropout2d(dropout), nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch))
        self.cbam = CBAM(out_ch) if use_cbam else nn.Identity()
        self.residual = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.relu = nn.ReLU(True)
    def forward(self, x): return self.relu(self.cbam(self.conv(x)) + self.residual(x))

class EncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__(); self.conv = ResidualConvBlock(in_ch, out_ch, dropout); self.pool = nn.MaxPool2d(2)
    def forward(self, x): f = self.conv(x); return self.pool(f), f

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, dropout=0.0):
        super().__init__(); self.up = nn.ConvTranspose2d(in_ch, in_ch//2, 2, stride=2); self.conv = ResidualConvBlock(in_ch//2 + skip_ch, out_ch, dropout)
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[2:] != skip.shape[2:]: x = F.interpolate(x, skip.shape[2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], 1))

class SiameseUNetCBAM(nn.Module):
    def __init__(self, in_channels=6, num_classes=3, encoder_channels=[48,96,192,384], decoder_channels=[192,96,48,24], dropout=0.25):
        super().__init__()
        self.input_norm = nn.BatchNorm2d(in_channels)
        self.enc1 = EncoderBlock(in_channels, encoder_channels[0], dropout*0.5)
        self.enc2 = EncoderBlock(encoder_channels[0], encoder_channels[1], dropout*0.5)
        self.enc3 = EncoderBlock(encoder_channels[1], encoder_channels[2], dropout)
        self.enc4 = EncoderBlock(encoder_channels[2], encoder_channels[3], dropout)
        self.bottleneck = ResidualConvBlock(encoder_channels[3], encoder_channels[3]*2, dropout)
        self.diff_attention = nn.Sequential(nn.Conv2d(encoder_channels[3]*2, encoder_channels[3]*2, 1), nn.BatchNorm2d(encoder_channels[3]*2), nn.ReLU(True), CBAM(encoder_channels[3]*2))
        self.dec4 = DecoderBlock(encoder_channels[3]*2, encoder_channels[3]*2, decoder_channels[0], dropout)
        self.dec3 = DecoderBlock(decoder_channels[0], encoder_channels[2]*2, decoder_channels[1], dropout)
        self.dec2 = DecoderBlock(decoder_channels[1], encoder_channels[1]*2, decoder_channels[2], dropout*0.5)
        self.dec1 = DecoderBlock(decoder_channels[2], encoder_channels[0]*2, decoder_channels[3], dropout*0.5)
        self.seg_head = nn.Sequential(nn.Conv2d(decoder_channels[3], decoder_channels[3], 3, padding=1, bias=False), nn.BatchNorm2d(decoder_channels[3]), nn.ReLU(True), nn.Conv2d(decoder_channels[3], num_classes, 1))
        self.change_head = nn.Sequential(nn.Conv2d(decoder_channels[3], decoder_channels[3], 3, padding=1, bias=False), nn.BatchNorm2d(decoder_channels[3]), nn.ReLU(True), nn.Dropout2d(dropout*0.5), nn.Conv2d(decoder_channels[3], decoder_channels[3]//2, 3, padding=1, bias=False), nn.BatchNorm2d(decoder_channels[3]//2), nn.ReLU(True), nn.Conv2d(decoder_channels[3]//2, 2, 1))
    def encode(self, x):
        x = self.input_norm(x); x, s1 = self.enc1(x); x, s2 = self.enc2(x); x, s3 = self.enc3(x); x, s4 = self.enc4(x)
        return self.bottleneck(x), [s1, s2, s3, s4]
    def forward(self, x1, x2):
        f1, sk1 = self.encode(x1); f2, sk2 = self.encode(x2)
        diff = self.diff_attention(torch.abs(f1 - f2)); combined = f1 + f2 + diff
        csk = [torch.cat([a, b], 1) for a, b in zip(sk1, sk2)]
        x = self.dec4(combined, csk[3]); x = self.dec3(x, csk[2]); x = self.dec2(x, csk[1]); x = self.dec1(x, csk[0])
        seg = self.seg_head(x); chg = self.change_head(x)
        if seg.shape[2:] != x1.shape[2:]:
            seg = F.interpolate(seg, x1.shape[2:], mode='bilinear', align_corners=False)
            chg = F.interpolate(chg, x1.shape[2:], mode='bilinear', align_corners=False)
        return {'seg': seg, 'chg': chg}

# ==========================================
# MODEL CACHE
# ==========================================
_cache = {'model': None, 'device': None}
MODEL_PATH = os.path.join(settings.BASE_DIR, 'model', 'best_model.pth')

def get_model():
    if _cache['model'] is not None: return _cache['model'], _cache['device']
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = SiameseUNetCBAM(in_channels=6, num_classes=3, encoder_channels=[48,96,192,384], decoder_channels=[192,96,48,24], dropout=0.25).to(device)
    if not os.path.exists(MODEL_PATH): raise FileNotFoundError(f"Model topilmadi: {MODEL_PATH}")
    ckpt = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict']); model.eval()
    _cache['model'] = model; _cache['device'] = device
    return model, device

# ==========================================
# INFERENCE
# ==========================================
def sliding_window_inference(model, img1, img2, device, patch_size=256, overlap=64):
    H, W, C = img1.shape; stride = patch_size - overlap
    seg_sum = np.zeros((3, H, W), dtype=np.float32); chg_sum = np.zeros((2, H, W), dtype=np.float32); count = np.zeros((H, W), dtype=np.float32)
    pad_h, pad_w = max(0, patch_size-H), max(0, patch_size-W)
    if pad_h > 0 or pad_w > 0:
        img1 = np.pad(img1, ((0,pad_h),(0,pad_w),(0,0)), mode='reflect')
        img2 = np.pad(img2, ((0,pad_h),(0,pad_w),(0,0)), mode='reflect')
        seg_sum = np.zeros((3, H+pad_h, W+pad_w), dtype=np.float32)
        chg_sum = np.zeros((2, H+pad_h, W+pad_w), dtype=np.float32)
        count = np.zeros((H+pad_h, W+pad_w), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, img1.shape[0]-patch_size+1, stride):
            for j in range(0, img1.shape[1]-patch_size+1, stride):
                p1 = torch.from_numpy(img1[i:i+patch_size, j:j+patch_size].transpose(2,0,1)).unsqueeze(0).float().to(device)
                p2 = torch.from_numpy(img2[i:i+patch_size, j:j+patch_size].transpose(2,0,1)).unsqueeze(0).float().to(device)
                out = model(p1, p2)
                seg_sum[:, i:i+patch_size, j:j+patch_size] += out['seg'][0].cpu().numpy()
                chg_sum[:, i:i+patch_size, j:j+patch_size] += out['chg'][0].cpu().numpy()
                count[i:i+patch_size, j:j+patch_size] += 1
    count = np.maximum(count, 1)
    seg_sum /= count[None]; chg_sum /= count[None]
    seg = np.argmax(seg_sum[:, :H, :W], axis=0).astype(np.uint8)
    chg_prob = torch.softmax(torch.from_numpy(chg_sum[:, :H, :W]), 0)[1].numpy()
    chg = (chg_prob > 0.5).astype(np.uint8)
    return seg, chg, chg_prob

# ==========================================
# VISUALIZATION CONSTANTS
# ==========================================
SEG_COLORS = {0: (40,40,40), 1: (34,197,94), 2: (239,68,68)}
SEG_NAMES = {0: "Background", 1: "Vegetation", 2: "Urban"}
CHANGE_TYPE_COLORS = {0:(40,40,40,0), 1:(239,68,68,200), 2:(34,197,94,200), 3:(249,115,22,200), 4:(59,130,246,200), 5:(168,85,247,200), 6:(234,179,8,200)}
CHANGE_TYPE_NAMES = {0:"O'zgarishsiz", 1:"Urbanizatsiya (Veg→Urban)", 2:"Yashillanish (Urban→Veg)", 3:"Degradatsiya (Veg→BG)", 4:"Tiklanish (BG→Veg)", 5:"De-urbanizatsiya (Urban→BG)", 6:"Yangi qurilish (BG→Urban)"}

def compute_change_types(seg_2020, seg_2024, change_map):
    ct = np.zeros_like(seg_2020, dtype=np.uint8)
    changed = change_map > 0
    ct[(seg_2020==1)&(seg_2024==2)&changed] = 1
    ct[(seg_2020==2)&(seg_2024==1)&changed] = 2
    ct[(seg_2020==1)&(seg_2024==0)&changed] = 3
    ct[(seg_2020==0)&(seg_2024==1)&changed] = 4
    ct[(seg_2020==2)&(seg_2024==0)&changed] = 5
    ct[(seg_2020==0)&(seg_2024==2)&changed] = 6
    return ct

def compute_statistics(change_map, change_type, seg_2020, seg_2024):
    total = change_map.size
    s = {
        'total_pixels': int(total),
        'change_pixels': int(np.sum(change_map>0)),
        'change_pct': float(np.sum(change_map>0)/total*100),
        'veg_2020_pct': float(np.sum(seg_2020==1)/total*100),
        'urban_2020_pct': float(np.sum(seg_2020==2)/total*100),
        'bg_2020_pct': float(np.sum(seg_2020==0)/total*100),
        'veg_2024_pct': float(np.sum(seg_2024==1)/total*100),
        'urban_2024_pct': float(np.sum(seg_2024==2)/total*100),
        'bg_2024_pct': float(np.sum(seg_2024==0)/total*100),
    }
    s['veg_delta_pct'] = round(s['veg_2024_pct'] - s['veg_2020_pct'], 2)
    s['urban_delta_pct'] = round(s['urban_2024_pct'] - s['urban_2020_pct'], 2)
    for ct_id in range(1, 7):
        px = int(np.sum(change_type == ct_id))
        s[f'type_{ct_id}_pixels'] = px
        s[f'type_{ct_id}_pct'] = float(px / total * 100)
    return s

def create_seg_image(seg):
    h, w = seg.shape; img = np.zeros((h, w, 3), dtype=np.uint8)
    for c, color in SEG_COLORS.items(): img[seg == c] = color
    return img.astype(np.float32) / 255

def create_binary_change_image(change_map):
    h, w = change_map.shape; img = np.zeros((h, w, 3), dtype=np.float32)
    img[change_map > 0] = [1, 0.27, 0.27]
    return img

def create_change_map_image(change_type):
    h, w = change_type.shape; img = np.zeros((h, w, 3), dtype=np.uint8)
    for ct_id, color in CHANGE_TYPE_COLORS.items():
        if ct_id > 0: img[change_type == ct_id] = color[:3]
    return img.astype(np.float32) / 255

def create_change_overlay(rgb, change_type, alpha=0.45):
    overlay = rgb.copy()
    for ct_id, color in CHANGE_TYPE_COLORS.items():
        if ct_id > 0:
            mask = change_type == ct_id
            c = np.array(color[:3]) / 255
            overlay[mask] = overlay[mask] * (1 - alpha) + c * alpha
    return np.clip(overlay, 0, 1)

def array_to_base64(arr):
    arr = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    from PIL import Image
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format='PNG')
    return base64.b64encode(buf.getvalue()).decode('utf-8')

def save_image_png(arr, path, dpi=200):
    fig, ax = plt.subplots(figsize=(10,10)); ax.imshow(arr); ax.axis('off')
    plt.savefig(path, dpi=dpi, bbox_inches='tight', pad_inches=0, facecolor='white'); plt.close()

def save_geotiff(data, profile, path):
    p = profile.copy(); p.update({'count': 1, 'dtype': 'uint8', 'compress': 'lzw'})
    with rasterio.open(path, 'w', **p) as dst: dst.write(data.astype(np.uint8), 1)

def plot_full_results(rgb_2020, rgb_2024, seg_2020, seg_2024, change_map, change_type, change_prob, overlay_2020, overlay_2024, stats, save_path, dpi=200):
    fig = plt.figure(figsize=(28, 16))
    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.25, wspace=0.15)
    titles = ["2020 RGB", "2024 RGB", "2020 Segmentatsiya", "2024 Segmentatsiya",
              "Binary Change Map", "Change Types", "2020 Overlay", "2024 Overlay"]
    imgs = [rgb_2020, rgb_2024, create_seg_image(seg_2020), create_seg_image(seg_2024),
            create_binary_change_image(change_map), create_change_map_image(change_type), overlay_2020, overlay_2024]
    for idx, (title, img) in enumerate(zip(titles, imgs)):
        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        ax.imshow(img); ax.set_title(title, fontsize=12, fontweight='bold'); ax.axis('off')
    fig.suptitle("Toshkent 2020-2024: To'liq tahlil natijalari", fontsize=16, fontweight='bold')
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white'); plt.close()

def plot_overlay_comparison(rgb_2020, rgb_2024, overlay_2020, overlay_2024, change_type, stats, save_path, dpi=200):
    fig, axes = plt.subplots(1, 2, figsize=(20, 10))
    axes[0].imshow(overlay_2020); axes[0].set_title("2020 + Aniqlangan o'zgarishlar", fontsize=14, fontweight='bold'); axes[0].axis('off')
    axes[1].imshow(overlay_2024); axes[1].set_title("2024 + Aniqlangan o'zgarishlar", fontsize=14, fontweight='bold'); axes[1].axis('off')
    patches_list = [mpatches.Patch(color=np.array(CHANGE_TYPE_COLORS[ct][:3])/255, label=f'{CHANGE_TYPE_NAMES[ct]} ({stats.get(f"type_{ct}_pct",0):.2f}%)') for ct in [1,2,3,4,5,6] if stats.get(f'type_{ct}_pct',0)>0.01]
    fig.legend(handles=patches_list, loc='lower center', ncol=3, fontsize=11, framealpha=0.9, bbox_to_anchor=(0.5,-0.02))
    fig.suptitle("Toshkent 2020-2024: Yer qoplami o'zgarishlari", fontsize=16, fontweight='bold')
    plt.tight_layout(); plt.savefig(save_path, dpi=dpi, bbox_inches='tight', facecolor='white'); plt.close()


# ==========================================
# FULL ANALYSIS
# ==========================================
def run_full_analysis(file1_path, file2_path):
    model, device = get_model()
    with rasterio.open(file1_path) as src:
        bands_2020 = src.read().transpose(1,2,0).astype(np.float32); profile = src.profile.copy()
    with rasterio.open(file2_path) as src:
        bands_2024 = src.read().transpose(1,2,0).astype(np.float32)

    rgb_2020, rgb_2024 = bands_to_rgb(bands_2020), bands_to_rgb(bands_2024)
    img1_norm, img2_norm = safe_normalize(bands_2020), safe_normalize(bands_2024)

    seg_2020, _, _ = sliding_window_inference(model, img1_norm, img1_norm, device)
    seg_2024, change_map, change_prob = sliding_window_inference(model, img1_norm, img2_norm, device)
    change_type = compute_change_types(seg_2020, seg_2024, change_map)
    stats = compute_statistics(change_map, change_type, seg_2020, seg_2024)
    overlay_2020 = create_change_overlay(rgb_2020, change_type)
    overlay_2024 = create_change_overlay(rgb_2024, change_type)

    session_id = uuid.uuid4().hex[:12]
    out_dir = os.path.join(settings.MEDIA_ROOT, 'results', session_id)
    os.makedirs(out_dir, exist_ok=True)

    dpi = 200
    save_image_png(rgb_2020, os.path.join(out_dir, 'rgb_2020.png'), dpi)
    save_image_png(rgb_2024, os.path.join(out_dir, 'rgb_2024.png'), dpi)
    save_image_png(create_seg_image(seg_2020), os.path.join(out_dir, 'seg_2020.png'), dpi)
    save_image_png(create_seg_image(seg_2024), os.path.join(out_dir, 'seg_2024.png'), dpi)
    save_image_png(create_binary_change_image(change_map), os.path.join(out_dir, 'change_map.png'), dpi)
    save_image_png(create_change_map_image(change_type), os.path.join(out_dir, 'change_types.png'), dpi)
    save_image_png(overlay_2020, os.path.join(out_dir, 'overlay_2020.png'), dpi)
    save_image_png(overlay_2024, os.path.join(out_dir, 'overlay_2024.png'), dpi)
    plot_full_results(rgb_2020, rgb_2024, seg_2020, seg_2024, change_map, change_type, change_prob, overlay_2020, overlay_2024, stats, os.path.join(out_dir, 'full_results.png'), dpi)
    plot_overlay_comparison(rgb_2020, rgb_2024, overlay_2020, overlay_2024, change_type, stats, os.path.join(out_dir, 'overlay_comparison.png'), dpi)
    save_geotiff(seg_2020, profile, os.path.join(out_dir, 'seg_2020.tif'))
    save_geotiff(seg_2024, profile, os.path.join(out_dir, 'seg_2024.tif'))
    save_geotiff(change_map, profile, os.path.join(out_dir, 'change_map.tif'))
    save_geotiff(change_type, profile, os.path.join(out_dir, 'change_types.tif'))
    with open(os.path.join(out_dir, 'statistics.json'), 'w') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    zip_path = os.path.join(out_dir, 'natijalar.zip')
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
        for fname in os.listdir(out_dir):
            if fname != 'natijalar.zip':
                zf.write(os.path.join(out_dir, fname), fname)

    images = {
        'rgb_2020': array_to_base64(rgb_2020),
        'rgb_2024': array_to_base64(rgb_2024),
        'seg_2020': array_to_base64(create_seg_image(seg_2020)),
        'seg_2024': array_to_base64(create_seg_image(seg_2024)),
        'change_map': array_to_base64(create_binary_change_image(change_map)),
        'change_types': array_to_base64(create_change_map_image(change_type)),
        'overlay_2020': array_to_base64(overlay_2020),
        'overlay_2024': array_to_base64(overlay_2024),
    }

    net = stats['urban_delta_pct']
    if net > 2: conclusion = f"Tahlil davomida {net:.1f}% sof shaharlashtirish aniqlandi. Hudud sezilarli darajada urbanizatsiya jarayoniga uchramoqda."
    elif net > 0: conclusion = f"Tahlil davomida {net:.1f}% sof shaharlashtirish aniqlandi. Hudud asta-sekin urbanizatsiya jarayoniga uchramoqda."
    elif net < -2: conclusion = f"Tahlil davomida {abs(net):.1f}% de-urbanizatsiya aniqlandi. Hududda yashil maydonlar ko'paymoqda."
    else: conclusion = f"Hududda sezilarli o'zgarish kuzatilmadi. Sof o'zgarish: {net:.1f}%."

    change_types_list = []
    for ct in [1,2,3,4,5,6]:
        pct = stats.get(f'type_{ct}_pct', 0)
        if pct > 0.01:
            change_types_list.append({
                'name': CHANGE_TYPE_NAMES[ct],
                'pct': round(pct, 2),
                'color': f'rgb({CHANGE_TYPE_COLORS[ct][0]},{CHANGE_TYPE_COLORS[ct][1]},{CHANGE_TYPE_COLORS[ct][2]})',
                'pixels': stats.get(f'type_{ct}_pixels', 0)
            })

    return {
        'images': images,
        'stats': stats,
        'conclusion': conclusion,
        'change_types': change_types_list,
        'session_id': session_id,
        'zip_url': f'{settings.MEDIA_URL}results/{session_id}/natijalar.zip',
    }


# ============================================================
# PAGE VIEWS
# ============================================================
def index(request):
    return render(request, 'index.html')

def dataset_view(request):
    return render(request, 'dataset.html')

def model_view(request):
    return render(request, 'model.html')


# ============================================================
# ANALYSIS VIEW — with login_required + daily limit check
# ============================================================
@login_required
def analysis(request):
    context = {}
    user = request.user

    if request.method == 'POST':
        # ---- Check daily limit ----
        allowed, reason = user.can_run_analysis()
        if not allowed:
            context['limit_reached'] = True
            context['limit_message'] = reason
            return render(request, 'analysis.html', context)

        file1 = request.FILES.get('first_period_file')
        file2 = request.FILES.get('second_period_file')
        if not file1 or not file2:
            context['error'] = "Ikkala fayl ham tanlanishi kerak!"
            return render(request, 'analysis.html', context)

        try:
            tmp_dir = os.path.join(settings.MEDIA_ROOT, 'tmp')
            os.makedirs(tmp_dir, exist_ok=True)
            path1 = os.path.join(tmp_dir, f'{uuid.uuid4().hex[:8]}_2020.tif')
            path2 = os.path.join(tmp_dir, f'{uuid.uuid4().hex[:8]}_2024.tif')
            for fobj, path in [(file1, path1), (file2, path2)]:
                with open(path, 'wb+') as f:
                    for chunk in fobj.chunks():
                        f.write(chunk)

            results = run_full_analysis(path1, path2)
            context['results'] = results

            # ---- Increment counter ----
            user.increment_analysis_count()

            # ---- Save to history ----
            AnalysisHistory.objects.create(
                user=user,
                session_id=results['session_id'],
                change_pct=results['stats'].get('change_pct', 0),
                urban_delta=results['stats'].get('urban_delta_pct', 0),
                conclusion=results['conclusion'],
                zip_url=results['zip_url'],
            )

            for p in [path1, path2]:
                try: os.remove(p)
                except: pass

        except FileNotFoundError:
            context['error'] = "Model topilmadi! model/ papkasiga best_model.pth faylini joylashtiring."
        except Exception as e:
            context['error'] = f"Tahlil xatosi: {str(e)}"

    # Pass limit info to template
    allowed, _ = user.can_run_analysis()
    today = timezone.now().date()
    if user.last_analysis_date != today:
        used = 0
    else:
        used = user.daily_analyses_count
    context['analyses_used'] = used
    context['analyses_limit'] = 3
    context['is_premium'] = user.premium_active

    return render(request, 'analysis.html', context)


# ============================================================
# PROFILE VIEW
# ============================================================
@login_required
def profile_view(request):
    user = request.user
    analyses = AnalysisHistory.objects.filter(user=user)[:20]
    topup_form = TopUpForm()

    # Check & update premium status
    _ = user.premium_active

    today = timezone.now().date()
    if user.last_analysis_date != today:
        used = 0
    else:
        used = user.daily_analyses_count

    context = {
        'analyses': analyses,
        'topup_form': topup_form,
        'analyses_used_today': used,
        'analyses_limit': 3,
    }
    return render(request, 'profile.html', context)


# ============================================================
# BALANCE TOP-UP (simulation)
# ============================================================
@login_required
def topup_balance(request):
    if request.method != 'POST':
        return redirect('profile')

    form = TopUpForm(request.POST)
    if form.is_valid():
        amount = form.cleaned_data['amount']
        request.user.balance += amount
        request.user.save(update_fields=['balance'])
        BalanceTopUp.objects.create(user=request.user, amount=amount)
        messages.success(request, f"{amount:,} so'm muvaffaqiyatli qo'shildi!")
    else:
        messages.error(request, "Noto'g'ri miqdor!")

    return redirect('profile')


# ============================================================
# BUY PREMIUM
# ============================================================
PREMIUM_PLANS = {
    '1day':   {'days': 1,   'price': 4999,   'label': '1 kunlik Premium'},
    '3month': {'days': 90,  'price': 15999,  'label': '3 oylik Premium'},
    '6month': {'days': 180, 'price': 29999,  'label': '6 oylik Premium'},
}

@login_required
def buy_premium(request):
    if request.method != 'POST':
        return redirect('profile')

    plan_key = request.POST.get('plan', '')
    plan = PREMIUM_PLANS.get(plan_key)

    if not plan:
        messages.error(request, "Noto'g'ri tarif tanlandi!")
        return redirect('profile')

    user = request.user
    if user.balance < plan['price']:
        messages.warning(
            request,
            f"Balansingizda yetarli mablag' yo'q. "
            f"Kerak: {plan['price']:,} so'm, balans: {user.balance:,} so'm. "
            f"Iltimos, balansni to'ldiring."
        )
        return redirect('profile')

    # Deduct balance and activate
    user.balance -= plan['price']
    user.save(update_fields=['balance'])
    user.activate_premium(plan['days'])

    messages.success(
        request,
        f"Tabriklaymiz! {plan['label']} muvaffaqiyatli faollashtirildi!"
    )
    return redirect('profile')


# ============================================================
# ADMIN DASHBOARD
# ============================================================
from django.contrib.admin.views.decorators import staff_member_required
from django.db.models import Sum, Count
from django.db.models.functions import TruncDate
from datetime import timedelta

@staff_member_required(login_url='/admin/login/')
def admin_dashboard(request):
    """Custom admin dashboard with stats, charts, and user management."""
    now = timezone.now()
    today = now.date()

    # --- Stats ---
    all_users = CustomUser.objects.all()
    total_users = all_users.count()
    premium_users = all_users.filter(is_premium=True, premium_until__gt=now).count()
    free_users = total_users - premium_users
    active_today = all_users.filter(last_login__date=today).count()
    new_today = all_users.filter(date_joined__date=today).count()
    total_analyses = AnalysisHistory.objects.count()
    analyses_today = AnalysisHistory.objects.filter(created_at__date=today).count()
    total_revenue = BalanceTopUp.objects.aggregate(total=Sum('amount'))['total'] or 0
    revenue_today = BalanceTopUp.objects.filter(
        created_at__date=today
    ).aggregate(total=Sum('amount'))['total'] or 0
    total_topups = BalanceTopUp.objects.count()
    total_balance = all_users.aggregate(total=Sum('balance'))['total'] or 0

    # --- Daily analyses chart (last 7 days) ---
    seven_days_ago = today - timedelta(days=6)
    daily_qs = (
        AnalysisHistory.objects
        .filter(created_at__date__gte=seven_days_ago)
        .annotate(date=TruncDate('created_at'))
        .values('date')
        .annotate(count=Count('id'))
        .order_by('date')
    )
    daily_map = {str(item['date']): item['count'] for item in daily_qs}
    daily_data = []
    for i in range(7):
        d = seven_days_ago + timedelta(days=i)
        daily_data.append({
            'date': d.strftime('%d.%m'),
            'count': daily_map.get(str(d), 0)
        })

    # --- Signups chart (last 7 days) ---
    signup_qs = (
        CustomUser.objects
        .filter(date_joined__date__gte=seven_days_ago)
        .annotate(date=TruncDate('date_joined'))
        .values('date')
        .annotate(count=Count('id'))
        .order_by('date')
    )
    signup_map = {str(item['date']): item['count'] for item in signup_qs}
    signup_data = []
    for i in range(7):
        d = seven_days_ago + timedelta(days=i)
        signup_data.append({
            'date': d.strftime('%d.%m'),
            'count': signup_map.get(str(d), 0)
        })

    # --- Recent activity ---
    recent_analyses = AnalysisHistory.objects.select_related('user').order_by('-created_at')[:5]
    recent_topups = BalanceTopUp.objects.select_related('user').order_by('-created_at')[:5]

    # --- Users list ---
    users = all_users.order_by('-date_joined')

    context = {
        'total_users': total_users,
        'premium_users': premium_users,
        'free_users': free_users,
        'active_today': active_today,
        'new_today': new_today,
        'total_analyses': total_analyses,
        'analyses_today': analyses_today,
        'total_revenue': f"{total_revenue:,}",
        'revenue_today': f"{revenue_today:,}",
        'total_topups': total_topups,
        'total_balance': f"{total_balance:,}",
        'daily_data': json.dumps(daily_data),
        'signup_data': json.dumps(signup_data),
        'recent_analyses': recent_analyses,
        'recent_topups': recent_topups,
        'users': users,
        'premium_pct': round(premium_users / total_users * 100, 1) if total_users > 0 else 0,
    }
    return render(request, 'admin_dashboard.html', context)


# ============================================================
# ADMIN LOGIN (custom)
# ============================================================
from django.contrib.auth import authenticate, login as auth_login

def admin_login(request):
    """Custom admin login page — only staff/superuser can log in."""
    if request.user.is_authenticated and request.user.is_staff:
        return redirect('admin_dashboard')

    error = None
    username_val = ''

    if request.method == 'POST':
        username_val = request.POST.get('username', '').strip()
        password = request.POST.get('password', '')

        # Try to authenticate — support both username and email
        user = authenticate(request, username=username_val, password=password)

        # If failed with username, try email lookup
        if user is None:
            try:
                from django.contrib.auth import get_user_model
                User = get_user_model()
                email_user = User.objects.get(email__iexact=username_val)
                user = authenticate(request, username=email_user.username, password=password)
            except Exception:
                pass

        if user is not None:
            if user.is_staff or user.is_superuser:
                auth_login(request, user, backend='django.contrib.auth.backends.ModelBackend')
                messages.success(request, f"Xush kelibsiz, {user.get_full_name() or user.username}!")
                return redirect('admin_dashboard')
            else:
                error = "Sizda admin huquqi yo'q. Faqat staff/superuser kirishi mumkin."
        else:
            error = "Username yoki parol noto'g'ri."

    return render(request, 'admin_login.html', {
        'error': error,
        'username': username_val,
    })