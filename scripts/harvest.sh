#!/bin/zsh
# Daily harvest of short-lived open radar archives (DWD ~2 days, CHMI ~3 days), then removal of dry days' raw
# volumes. Official QPE files (RADOLAN RW, CHMI MERGE) are always kept. Scheduled by
# ~/Library/LaunchAgents/com.radarwow.harvest.plist; log in ~/.cache/radarwow/tools/harvest.log.
cd ~/aircast/radar-wow || exit 1
PY=.venv/bin/python
echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') harvest start"
$PY -I radarwow-verify/scripts/dwd_fetch.py ~/.cache/radarwow/dwd 2>&1 | grep -v "Not Found" | tail -3
$PY -I radarwow-verify/scripts/chmi_fetch.py ~/.cache/radarwow/chmi 2>&1 | grep -v "Not Found" | tail -3
$PY -I radarwow-verify/scripts/prune_dry_days.py 2>&1 | grep -v "##\|Warn" | tail -3
echo "disk used: $(du -sh ~/.cache/radarwow/dwd ~/.cache/radarwow/chmi | tr '\n' ' ')"
echo "=== $(date -u '+%Y-%m-%d %H:%M UTC') harvest end"
