# Raspberry Pi access (Step 5+ on-device runs)

| Item | Value |
|---|---|
| Username | `sudhansu_biswal` |
| Hostname | `rpi` → `rpi.local` |
| Last seen IP | 10.10.63.202 on NITD Wi-Fi (2026-11-12; DHCP, changes; NITD is a /22: 10.10.60.0-10.10.63.255) |
| SSH key on this PC | `~/.ssh/id_ed25519_rpi` (comment `llm-eval-laptop-to-rpi`) |
| Board | **Raspberry Pi 4 Model B Rev 1.4**: 4x Cortex-A72 @ 1.8 GHz, 2 GB RAM (1843 MB usable), NEON (asimd) |
| OS | Raspberry Pi OS 2026-10-06 (64-bit, pi-gen stage4), kernel 6.18.60 aarch64, gcc 14.2.0; set up with Raspberry Pi Imager / cloud-init |
| Storage | boots from USB SSD "CONSISTENT SSD S6 128GB" |

The PC must be on the same network as the Pi (connect its Wi-Fi to `NITD`; wired Ethernet 10.10.39.x cannot see it). If `rpi.local` fails, `arp -a | grep dc-a6-32-f2-1d-b6` on the NITD Wi-Fi gives the IP; scanning only 10.10.60.x is not enough (/22).

One-time key install (asks for the Pi password):

```bash
ssh-copy-id -i ~/.ssh/id_ed25519_rpi.pub sudhansu_biswal@rpi.local
```

Then log in without a password (key installed and working since 2026-11-11). If `rpi.local` does not resolve, use the IP and check the saved host key under its name:

```bash
ssh -i ~/.ssh/id_ed25519_rpi sudhansu_biswal@rpi.local
```

```bash
ssh -i ~/.ssh/id_ed25519_rpi -o HostKeyAlias=rpi.local sudhansu_biswal@10.10.60.132
```

## Shut down / reboot safely

Always shut down before unplugging the power (pulling the plug can corrupt the SSD). From this PC:

```bash
ssh -i ~/.ssh/id_ed25519_rpi sudhansu_biswal@rpi.local 'sudo shutdown -h now'
```

`sudo` asks for the Pi password, so run it yourself in a terminal; `-t` lets the password prompt work:

```bash
ssh -t -i ~/.ssh/id_ed25519_rpi sudhansu_biswal@rpi.local 'sudo shutdown -h now'
```

Claude cannot do this step: on this Pi both `sudo` and `systemctl poweroff` require the password (checked 2026-11-11). Wait until the green LED stops blinking (~10 s) before unplugging. Reboot instead: `sudo reboot`.

## Thermal monitor (GUI)

`step_5/tools/pi_monitor.py` runs on the Pi (standard library only) and serves live charts of SoC temperature,
per-core clock, CPU load and the firmware throttle flags at **http://10.10.60.132:8765** (any browser on NITD).
Every 1 s sample is also appended to `~/saja/results/thermal_log.csv`. It does not restart after a reboot; start it with:

```bash
ssh -i ~/.ssh/id_ed25519_rpi sudhansu_biswal@rpi.local 'cd ~/saja && (setsid nohup python3 tools/pi_monitor.py --port 8765 > results/pi_monitor.out 2>&1 < /dev/null &)'
```

No passwords or keys are stored in this file.

## Run progress monitor (PC side, read-only)

`step_5/tools/run_monitor.py` runs on the PC (Python standard library and the Windows OpenSSH client, nothing on
the Pi). Every 30 s it makes one SSH connection with the key above and runs only read commands (`cat`, `tail`, `ps`,
`vcgencmd`). It serves **http://localhost:8090** with runs done / running / queued, the expected finish time, the
value of each run as it finishes, temperature, heat-guard pauses, throttle flags and the log tail.

Without `--host` it tries `rpi.local`, then **10.10.60.98** (address on 16 Dec), each IP first with the saved
`rpi.local` host key. If the Pi has a new address, pass it: `run_monitor.bat --host 10.10.6x.y`.

```bat
step_5\tools\run_monitor.bat                          :: Step 5 v3 R7 run: ~/saja/step5_v3 (bench + PPL, 78 runs)
step_5\tools\run_monitor.bat --plan step5             :: November phase 3 PPL run: ~/saja/results
step_5\tools\run_monitor.bat --log ~/saja/step5_v3/r7.log
```

R7 plan: the job list is the one in `step5_r7_pi.py` (`files()`), results come from `results/bench.json` and
`results/ppl.json` (or the `bench ...` / `ppl ...` log lines), running jobs from `ps` (`saja2` / `r7_llama`). The log
followed is the newest `*.log` / `*.out` in `~/saja/step5_v3` (or `--log`).
