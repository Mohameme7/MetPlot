FROM python:3.12

ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYWEBVIEW_GUI=qt
ENV QT_API=pyqt5
ENV QT_QPA_PLATFORM=xcb

WORKDIR /app

# GIS deps + Qt/X11 runtime libs (NOT python3-pyqt5 — wrong interpreter)
RUN apt-get update && apt-get install -y \
    proj-bin proj-data libproj-dev libgeos-dev gdal-bin libgdal-dev \
    libgl1 libglx-mesa0 libegl1 \
    libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 \
    libxcb-shape0 libxcb-xinerama0 \
    libnss3 libnspr4 \
    libxcomposite1 libxdamage1 libxfixes3 libxrender1 \
    libxrandr2 libxtst6 libxi6 \
    libasound2 libglib2.0-0 libdbus-1-3 \
    libatk1.0-0 libatk-bridge2.0-0 libcups2 libgbm1 \
    fonts-liberation \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Install PyQt5 via pip so it matches THIS interpreter
RUN pip install --no-cache-dir pywebview PyQt5==5.15.11 PyQtWebEngine==5.15.6 pywebview[qt]
RUN pip install --no-cache-dir pywebview qtpy PyQt5==5.15.11 PyQtWebEngine==5.15.6
COPY . .
ENV PYTHONPATH=/app

EXPOSE 8000
CMD ["python", "-m", "GUI.main"]