# One image for every lab container (victim, client, attacker).
# Only standard networking / test tools; no malware, no exploits.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        nginx openssl dnsmasq openssh-server openssh-client sshpass \
        curl ca-certificates dnsutils iproute2 iputils-ping procps \
        nmap hping3 hydra slowhttptest python3 \
    && rm -rf /var/lib/apt/lists/*

# Victim services: throwaway SSH account, self-signed TLS, a basic-auth "login" page.
RUN useradd -m -s /bin/bash labuser && echo 'labuser:Lab-Throwaway-2026' | chpasswd \
    && mkdir -p /run/sshd && ssh-keygen -A \
    && sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication yes/' /etc/ssh/sshd_config \
    && openssl req -x509 -nodes -newkey rsa:2048 -days 365 -subj "/CN=victim.lab.internal" \
        -keyout /etc/ssl/private/lab.key -out /etc/ssl/certs/lab.crt \
    && printf 'labuser:%s\n' "$(openssl passwd -apr1 Lab-Throwaway-2026)" > /etc/nginx/htpasswd \
    && mkdir -p /var/www/lab \
    && head -c 2000 /dev/urandom | base64 > /var/www/lab/index.html \
    && head -c 200000 /dev/urandom > /var/www/lab/small.bin \
    && head -c 2000000 /dev/urandom > /var/www/lab/big.bin
COPY nginx.conf /etc/nginx/sites-enabled/default
COPY victim.sh client.sh /usr/local/bin/
COPY attacks/ /attacks/
RUN chmod +x /usr/local/bin/*.sh /attacks/*.sh
