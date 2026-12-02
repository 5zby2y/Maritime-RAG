FROM python:3.12-slim
WORKDIR /app

ENV PIP_INDEX_URL=https://mirrors.aliyun.com/pypi/simple/ \
    PIP_TRUSTED_HOST=mirrors.aliyun.com \
    MPLCONFIGDIR=/tmp/matplotlib

RUN sed -i 's|deb.debian.org|mirrors.aliyun.com|g' /etc/apt/sources.list.d/debian.sources 2>/dev/null || true \
    && apt-get update \
    && apt-get install -y --no-install-recommends fonts-wqy-zenhei fontconfig \
    && fc-cache -fv \
    && rm -rf /var/lib/apt/lists/*

RUN printf "[global]\nindex-url = https://mirrors.aliyun.com/pypi/simple/\ntrusted-host = mirrors.aliyun.com\ntimeout = 30\n" > /etc/pip.conf

COPY deploy/requirements.txt /tmp/requirements.txt
COPY deploy/wheels /wheels
RUN pip install --no-cache-dir --no-index --find-links=/wheels -r /tmp/requirements.txt && rm -rf /wheels

RUN pip install --no-cache-dir python-docx openpyxl pandas matplotlib pillow reportlab \
    && mkdir -p /etc/matplotlib \
    && printf "font.sans-serif: WenQuanYi Zen Hei, DejaVu Sans\naxes.unicode_minus: False\n" > /etc/matplotlib/matplotlibrc

RUN pip install --no-cache-dir \
    seaborn scipy plotly folium pyecharts wordcloud jieba networkx \
    shapely pyproj geopy geographiclib geopandas \
    python-pptx pdfplumber pypdf xlsxwriter mammoth \
    beautifulsoup4 Markdown tabulate PyYAML chardet \
    psycopg2-binary SQLAlchemy

ENV MATPLOTLIBRC=/etc/matplotlib/matplotlibrc

COPY backend backend
COPY main.py .
COPY frontend/dist frontend/dist
RUN mkdir -p data workspace
CMD ["uvicorn","backend.app.main:app","--host","0.0.0.0","--port","8000"]
