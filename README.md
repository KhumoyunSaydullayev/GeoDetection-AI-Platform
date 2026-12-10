# 🛰️ GeoDetection — AI Satellite Earth Observation & Change Detection Platform

<p align="center">
  <img src="https://img.shields.io/badge/Framework-Django-092E20?style=for-the-badge&logo=django&logoColor=white" alt="Django" />
  <img src="https://img.shields.io/badge/AI%20Engine-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/Domain-Remote%20Sensing%20%26%20GIS-blue?style=for-the-badge" alt="Remote Sensing" />
  <img src="https://img.shields.io/badge/Frontend-HTML5%20%2F%20Bootstrap%20%2F%20JS-orange?style=for-the-badge" alt="Frontend" />
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License" />
</p>

---

## 📌 Overview / Loyiha haqida

### English
**GeoDetection** is an AI-powered geospatial web application built with **Django** and **PyTorch**. The system processes multi-temporal high-resolution satellite imagery (e.g. Tashkent 2020 vs 2024 Sentinel/Landsat rasters) to automatically detect urban expansion, infrastructure construction, vegetation variations, and environmental surface modifications using deep convolutional neural networks.

### O‘zbekcha
**GeoDetection** — bu **Django** va **PyTorch** asosida yaratilgan sun'iy intellektga asoslangan geofazoviy veb-platforma. Tizim turli davrlarda (masalan, Toshkent shahrining 2020 va 2024 yillardagi sun'iy yo'ldosh tasvirlari) olingan multispektral suratlarni chuqur o'qitilgan neyron tarmoqlar orqali taqqoslaydi hamda shahar infratuzilmasi, qurilishlar va yer maydonlaridagi o'zgarishlarni (Change Detection) avtomatik aniqlab xaritada ko'rsatib beradi.

---

## 🚀 Key Features / Asosiy imkoniyatlar

- 🛰️ **Bitemporal Satellite Analysis:** Upload pre-event and post-event satellite imagery tiles for real-time inference.
- 🧠 **Deep Learning Change Detection:** Neural network segmentation detecting land-use transformations.
- 📊 **Interactive Analysis Dashboard:** Visual diff rendering, change heatmaps, and statistical metrics.
- 👥 **Role-Based Web Interface:** Admin dashboard, analyst views, and dataset management portals.

---

## 📁 Repository Structure / Tuzilishi

```text
├── geodetection/                  # Core Django geospatial application
│   ├── adapters.py                # PyTorch image preprocessing & inference adapter
│   ├── forms.py                   # Image upload & configuration forms
│   ├── models.py                  # Database entities for uploads & detection results
│   └── views.py                   # Web controllers & inference endpoints
├── project/                       # Django project settings and routing
├── template/                      # HTML5 templates (Dashboard, Analysis, Datasets)
├── static/                        # CSS styles, JS handlers, and graphics
└── manage.py                      # Django CLI utility
```

---

## 🛠️ Installation & Setup

1. Clone this repository:
   ```bash
   git clone https://github.com/KhumoyunSaydullayev/GeoDetection-AI-Platform.git
   cd GeoDetection-AI-Platform
   ```
2. Create and activate a Python virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. Install dependencies:
   ```bash
   pip install django torch torchvision opencv-python numpy rasterio pillow
   ```
4. Run migrations and start the development server:
   ```bash
   python manage.py migrate
   python manage.py runserver
   ```
5. Open `http://127.0.0.1:8000/` in your browser.

> [!NOTE]
> The pre-trained PyTorch model checkpoint (`best_model.pth`) should be placed in the `model/` directory before initiating inference.

---

## 👨‍💻 Author
**Khumoyun Saydullayev**  
Master's Degree Research Project (MDI) - KIUT  
GitHub: [@KhumoyunSaydullayev](https://github.com/KhumoyunSaydullayev)
