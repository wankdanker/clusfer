chown root:clusfer /etc/clusfer/worker.env /etc/clusfer/gateway.env /etc/clusfer/keys || :
chmod 640 /etc/clusfer/worker.env /etc/clusfer/gateway.env /etc/clusfer/keys || :
systemctl daemon-reload >/dev/null 2>&1 || :
exit 0
