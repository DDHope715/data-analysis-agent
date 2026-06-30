FROM python:3.12-slim

WORKDIR /workspace

RUN pip install uv -i https://mirrors.aliyun.com/pypi/simple/

COPY pyproject.toml uv.toml ./
RUN uv sync --no-dev

COPY . .

EXPOSE 5000
CMD ["uv", "run", "python", "-m", "app.server"]
