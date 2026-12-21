FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    MNIST_DATA_DIR=/data/mnist \
    KAGGLEHUB_CACHE=/data/kagglehub \
    MPLCONFIGDIR=/tmp/matplotlib \
    OMPI_ALLOW_RUN_AS_ROOT=1 \
    OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 \
    OMPI_MCA_btl_vader_single_copy_mechanism=none

WORKDIR /app

# Install OpenMPI runtime, headers, C compiler for mpi4py, and OpenSSH for multi-container MPI
RUN apt-get update && apt-get install -y --no-install-recommends \
    openmpi-bin \
    libopenmpi-dev \
    gcc \
    openssh-client \
    openssh-server \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /run/sshd /root/.ssh \
    && ssh-keygen -t rsa -b 2048 -N "" -f /root/.ssh/id_rsa \
    && cp /root/.ssh/id_rsa.pub /root/.ssh/authorized_keys \
    && chmod 700 /root/.ssh \
    && chmod 600 /root/.ssh/authorized_keys /root/.ssh/id_rsa \
    && printf "Host *\n\tStrictHostKeyChecking no\n\tUserKnownHostsFile /dev/null\n\tLogLevel ERROR\n" > /root/.ssh/config \
    && sed -i 's/#PermitRootLogin prohibit-password/PermitRootLogin yes/' /etc/ssh/sshd_config \
    && sed -i 's/#PubkeyAuthentication yes/PubkeyAuthentication yes/' /etc/ssh/sshd_config

COPY requirements-docker.txt .

# Install CPU-only PyTorch on x86_64 (avoids multi-GB CUDA wheels) and standard PyPI wheel on ARM64
RUN if [ "$(uname -m)" = "x86_64" ]; then \
        pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch; \
    else \
        pip install --no-cache-dir torch; \
    fi \
    && pip install --no-cache-dir -r requirements-docker.txt

# Copy project source, web demo, and output directories
COPY src/ ./src/
COPY web_demo/ ./web_demo/
COPY docs/ ./docs/
COPY figures/ ./figures/

RUN mkdir -p /data/mnist /data/kagglehub /tmp/matplotlib

EXPOSE 8000

CMD ["sh", "-c", "python src/benchmark.py --backend mpi --epochs 1 --batch-size 128 --process-list 1 2 4 8 && python src/plot_scalability.py"]
