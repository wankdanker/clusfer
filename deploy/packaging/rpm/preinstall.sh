getent group clusfer >/dev/null || groupadd -r clusfer
getent passwd clusfer >/dev/null || useradd -r -g clusfer -d /var/lib/clusfer -s /sbin/nologin -c "clusfer" clusfer
for g in video render; do
    getent group "$g" >/dev/null && usermod -a -G "$g" clusfer || :
done
exit 0
