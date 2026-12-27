---
title: "Initial Setup of a Duckiebot for Experiments 3 and 4"
author: "Torbjörn E. M. Nordling"
date: "2026-12-24"
version: "0.1"
license: "CC-BY-4.0"
purpose: "One-time setup of a Duckiebot DB17 for Experiments 3 and 4: network and unique hostname, packages, Python environment, copying the Pi scripts, motor mapping, sensor wiring, and a check without moving the robot."
---

# Initial setup for Experiments 3 and 4 (do once per robot)

Do these steps **once per robot, before the first session**.
The protocols of [Experiment 3](protocol-experiment3.md) and [Experiment 4](protocol-experiment4.md) assume all of it is done and contain only the experiment commands.

Course policy on AI use: as in the [task description](lecture-task-description.md).
Ask about one step at a time, and do each step yourself.

Platform: Duckiebot DB17 (Raspberry Pi 3B, Raspberry Pi OS Lite "Trixie", Adafruit motor HAT).

## Placeholders

| Placeholder | Meaning | Example |
|---|---|---|
| `<ROBOT>` | Robot name, R1 to R8 | `R8` |
| `<robot-lowercase>` | The robot name in lower case | `r8` |
| `<user>` | Login user on the Pi: the account you created when you flashed the SD card, not the hostname | `duck` |
| `<robot-ip>` | IP address of the Pi on the lab network, needed only when `duckie-<robot-lowercase>.local` does not connect | `192.168.50.132` |
| `<WIFI_SSID>`, `<WIFI_PASSWORD>` | Lab Wi-Fi (or repeater) the robot should join at every start | |
| `<REPO>` | Your clone of `course-automatic-control-experiment-duckiebot` on the laptop | `D:/LAB/course-automatic-control-experiment-duckiebot` |

## Which terminal each command runs in

| Mark | Where | How you get there |
|---|---|---|
| **(Pi)** | A shell on the robot | An SSH session from the laptop, or a screen and keyboard on the Pi. The prompt reads `<user>@<hostname>:~ $`, for example `duck@duckie-r8:~ $`. |
| **(laptop)** | PowerShell or Git Bash on your computer | A normal terminal. The prompt does not show the robot's name. |

The Pi has no SSH access until step 1 has put it on the network, so do step 1 on a screen and keyboard (or over any network that already reaches it).
After step 3 the prompt starts with `(duckie-venv)` because the Python environment is active; that is expected.

---

## 1. Network and hostname (Pi)

**Why:** during the lab you control the robot only over SSH. If the Pi does not join the lab network on its own after a battery change, you lose the robot until someone connects a screen.
Trixie manages Wi-Fi with NetworkManager (`nmcli`). A saved profile with the highest `autoconnect-priority` is joined first at boot.

```bash
sudo raspi-config nonint do_wifi_country TW     # radio rules for Taiwan; without it the Wi-Fi may stay off
sudo rfkill unblock wifi                        # make sure the radio is not blocked
sudo nmcli dev wifi rescan
sudo nmcli dev wifi list                        # <WIFI_SSID> must be in the list (the Pi 3B sees only 2.4 GHz)
```

Create the profile once (if `nmcli con show` already lists one for `<WIFI_SSID>`, **modify** it instead, so that you don't get two):

```bash
sudo nmcli con add type wifi ifname wlan0 con-name lab-repeater ssid "<WIFI_SSID>" \
     wifi-sec.key-mgmt wpa-psk wifi-sec.psk "<WIFI_PASSWORD>" \
     connection.autoconnect yes connection.autoconnect-priority 999
```

Check the order of all saved Wi-Fi profiles; the lab one must be on top:

```bash
nmcli -f NAME,TYPE,AUTOCONNECT,AUTOCONNECT-PRIORITY con show | grep wifi | sort -k4 -nr
```

Lower another profile if it is above the lab one (it stays as a fallback):

```bash
sudo nmcli con modify "<other-profile>" connection.autoconnect-priority 0
```

Switch now (this drops your SSH session if you were connected over another network; reconnect on the new address):

```bash
sudo nmcli con up lab-repeater
hostname -I                                     # the IP address <robot-ip>, the fallback to the name below
```

Give the robot its own name, `duckie-<robot-lowercase>`, such as `duckie-r8` for R8.
Every Duckiebot needs its own unique hostname, `duckie-r1` to `duckie-r8`:
two robots with the same name on the same local network conflict, and you may reach the wrong robot.
Once the name is set, the laptop reaches the robot as `duckie-<robot-lowercase>.local`, such as `duckie-r8.local`, on the same local network, so you do not need to find its IP address.
The second line keeps `/etc/hosts` in step with the new name; without it `sudo` can print `unable to resolve host`:

```bash
sudo hostnamectl set-hostname duckie-<robot-lowercase>      # e.g. duckie-r8
sudo sed -i 's/^127.0.1.1.*/127.0.1.1\tduckie-<robot-lowercase>/' /etc/hosts
grep 127.0.1.1 /etc/hosts                                   # must print 127.0.1.1 and the new name
hostname                                                    # must print duckie-<robot-lowercase>, this robot's own name
```

If `grep` prints nothing, `/etc/hosts` had no `127.0.1.1` line and `sed` changed nothing: add the line by hand with `sudo nano /etc/hosts`.

Check that it survives a reboot:

```bash
sudo reboot
```

Then, after about one minute, check the name and connect **(laptop)**:

```bash
ping duckie-<robot-lowercase>.local             # must answer; Ctrl+C stops it
ssh <user>@duckie-<robot-lowercase>.local
```

`<user>` is the Linux account, for example `duck`, **not** the hostname.
`ssh duckie-r8@duckie-r8.local` fails with `Permission denied` because no such account exists.
If `ping` gets no answer, the laptop cannot resolve the name: use the IP address from `hostname -I` instead, as in `ssh <user>@<robot-ip>`, in this and every later command.
If you don't know the account name, run `ls /home` on the Pi's own screen.

## 2. Clock, packages and I2C (Pi)

**Why:** the Pi has no battery clock and the run names carry the date; the scripts need `numpy`, `gpiozero`/`lgpio` (sensor and LED) and the motor HAT library; the motor HAT talks over I2C.

```bash
timedatectl                       # "System clock synchronized: yes" when the network has internet
# without internet, set the clock by hand:  sudo date -s "YYYY-MM-DD HH:MM:SS"

sudo apt update
sudo apt install -y python3-venv python3-pip python3-numpy python3-gpiozero python3-lgpio i2c-tools python3-smbus

sudo raspi-config nonint do_i2c 0           # switch I2C on
sudo usermod -aG gpio,i2c $USER             # GPIO and I2C without sudo
sudo reboot
```

After the reboot:

```bash
i2cdetect -y 1                    # the motor HAT must show up as 60
```

## 3. Python environment (Pi)

**Why:** Trixie refuses `pip install` outside a virtual environment (`externally-managed-environment`).
`--system-site-packages` lets the environment also see the apt packages of step 2 (`numpy`, `gpiozero`, `lgpio`).

```bash
python3 -m venv --system-site-packages ~/duckie-venv
~/duckie-venv/bin/pip install adafruit-circuitpython-motorkit numpy
echo 'source ~/duckie-venv/bin/activate' >> ~/.bashrc       # activate it at every login
source ~/.bashrc
```

Check the environment:

```bash
which python3        # must print /home/<user>/duckie-venv/bin/python3
python3 -c "import numpy, gpiozero, lgpio, smbus; from adafruit_motorkit import MotorKit; print('libs OK')"
python3 -c "from adafruit_motorkit import MotorKit; MotorKit(); print('motor HAT OK')"
pip list 2>/dev/null | grep -i -E "numpy|gpiozero|lgpio|motorkit|smbus"
```

Both checks must print `OK`. The second one needs the motor HAT on I2C (step 2).
`ModuleNotFoundError: numpy` means the environment is not active (`source ~/duckie-venv/bin/activate`) or was made without `--system-site-packages`.
`gpiozero`, `lgpio` and `smbus` come from apt (step 2) and are visible in the environment only because of `--system-site-packages`.

## 4. Copy the experiment scripts to the robot (laptop)

**Why:** all Pi scripts of both experiments go into **one flat folder**, `~/exp3_4`, because the Experiment 4 runner imports the sensor and motor code of Experiment 3 from its own folder.
The Pi scripts come from `scripts/pi/` of this repository, and the controller code `duckiebot_analysis` from `src/`.
The Pi scripts run from `~/exp3_4`, so Python finds `duckiebot_analysis` beside them.

```bash
cd <REPO>
ssh <user>@duckie-<robot-lowercase>.local "mkdir -p ~/exp3_4"
scp scripts/pi/hcsr04_test.py scripts/pi/wall_experiment.py scripts/pi/straight_line_pi.py scripts/pi/schedule_R6_example.json <user>@duckie-<robot-lowercase>.local:exp3_4/
scp -r src/duckiebot_analysis <user>@duckie-<robot-lowercase>.local:exp3_4/
```

Repeat the `scp` whenever you change a script or your schedule file on the laptop.
`scp` needs a destination: `<user>@duckie-<robot-lowercase>.local:exp3_4/`, with the colon.
Each of the `ssh` and `scp` lines asks for the password of `<user>`; nothing is shown while you type it.

## 5. Stop the robot's own driver (Pi, at every power-up)

**Why:** a background service holds the motors; while it runs, our scripts can't drive them.

```bash
sudo systemctl stop cherry
```

## 6. Motor mapping: which channel is the left wheel, and which sign is forward (Pi)

**Why:** every script turns "left wheel forward at duty u" into a motor-HAT channel and a sign through `~/fresh_motor_study/metadata/motor_mapping.json` (the same file as in Experiment 2).
If the mapping is wrong, Task 1 and 2 data show the wrong wheel as faster, and in Experiment 4 the controller corrects in the wrong direction and steers the robot into the wall.

```bash
cat ~/fresh_motor_study/metadata/motor_mapping.json
```

The file must contain your robot with `"verified": true`. If the file or your robot's entry is missing, create it with this example, the default of the scripts, which you must check on your robot because the mappings recorded in `data/raw/` differ between robots:

```bash
mkdir -p ~/fresh_motor_study/metadata
cat > ~/fresh_motor_study/metadata/motor_mapping.json <<'EOF'
{"<ROBOT>": {"L": {"channel": 1, "forward_sign": 1}, "R": {"channel": 2, "forward_sign": -1}, "verified": false}}
EOF
```

(If the file already holds other robots, add your entry to it instead of overwriting it.)

Check it **with the robot on a stand, wheels in the air**:

```bash
cd ~/exp3_4
python3 wall_experiment.py straight --robot <ROBOT> --left 0.5 --right 0 --seconds 1 --yes    # only the LEFT wheel may turn, forward
python3 wall_experiment.py straight --robot <ROBOT> --left 0 --right 0.5 --seconds 1 --yes    # only the RIGHT wheel may turn, forward
```

- Wrong wheel turns → swap the two `channel` values.
- Right wheel, but backward → flip that wheel's `forward_sign` (1 ↔ −1).
- Both correct → set `"verified": true` (edit with `nano ~/fresh_motor_study/metadata/motor_mapping.json`).

## 7. Sensor wiring and check (Pi)

**Why:** the side ultrasonic sensor is the only feedback in both experiments. A wiring fault or a noisy reading makes every later run useless, so check it before any driving.

The scripts use **BCM** GPIO numbers, which are **not** the physical pin numbers of the header. Wire to the physical pins in the last column:

| HC-SR04 pin | Pi function | BCM number (script) | Physical header pin |
|---|---|---|---|
| VCC | 5 V | | 2 or 4 |
| GND | ground | | 6, 9 or 14 |
| Trig | trigger | GPIO19 | 35 |
| Echo | echo | GPIO21 | 40 |

Echo goes **through a voltage divider**: 220 Ω in series to the pin, and 330–470 Ω from the pin to ground (the Pi pins are not 5 V tolerant).
GPIO21 is also the green sync LED of the Experiment 2 recordings: **unplug Echo while you record Experiment 2 clips**.

If you wired Trig and Echo to other pins, tell every script their BCM numbers with `--trig` and `--echo`. For example, physical pin 19 is GPIO10 and physical pin 21 is GPIO9:

```bash
python3 hcsr04_test.py wiring --trig 10 --echo 9
```

`hcsr04_test.py`, `wall_experiment.py` and `straight_line_pi.py` all take `--trig` and `--echo`; add them to every command of the experiments. Rewiring to the defaults above avoids this.

```bash
cd ~/exp3_4
python3 hcsr04_test.py wiring
```
Point the sensor at a flat board about 30 cm away. Expected: `verdict: OK` and a median within a few mm of a ruler measurement.

```bash
python3 hcsr04_test.py repeat --label motors_off
```
Board at 300 mm, motors off. Expected: a spread (robust sigma) of about 3–4 mm. This is the noise level your controller will see.

```bash
python3 hcsr04_test.py range --distances 0.1 0.2 0.3 0.4 0.5
```
Move the board to each distance when asked. Expected: `working range: 10 cm to 50 cm` (or wider). The experiments use 150–450 mm, so this range must cover it.

## 8. Check the scripts without moving the robot (Pi)

**Why:** `--simulate` runs the full program with a simulated robot and wall, no motors and no sensor. If these runs fail, the problem is in the software setup, not in your experiment or your wiring.

```bash
cd ~/exp3_4
python3 hcsr04_test.py wiring --simulate --yes
python3 wall_experiment.py fixed --simulate --yes --robot <ROBOT> --wall-side L --duties 0.6
python3 straight_line_pi.py --schedule schedule_R6_example.json --sequence F1:8 --simulate
```

Expected: the first ends with `verdict: OK`, the second prints `exp1_duty0.60.csv: near after … s`, the third ends with `ended: done`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `ssh` says `Permission denied` | Wrong account or password. Use the Linux account (`ls /home` on the Pi), not the hostname |
| `ping duckie-<robot-lowercase>.local` gets no answer | The laptop cannot resolve the name, or the robot is on another network. Use `<robot-ip>` from `hostname -I` (step 1) |
| `ssh` times out after the Wi-Fi change | Find the new address: `arp -a` on the laptop, the router's client list, or `hostname -I` on a screen |
| Lab SSID not in `nmcli dev wifi list` | The Pi 3B has 2.4 GHz only: switch on the 2.4 GHz band of the router or repeater |
| Two profiles for the same network | `nmcli con show`, then `sudo nmcli con delete <UUID>` of the one you don't want |
| `sudo: unable to resolve host` | The `127.0.1.1` line of `/etc/hosts` does not match `hostname` (step 1) |
| `error: externally-managed-environment` | Install inside `~/duckie-venv` (step 3) |
| `ModuleNotFoundError: No module named 'numpy'` | `source ~/duckie-venv/bin/activate`, then `pip install numpy` |
| `i2cdetect` doesn't show 60 | Reseat the HAT, check `dtparam=i2c_arm=on` in `/boot/firmware/config.txt`, reboot |
| Motors don't move but no error | `sudo systemctl stop cherry` (step 5) |
| Warning "mapping not verified" | Do step 6 |
| Sensor: `no_echo_start` or all dropouts | 5 V and GND, Trig and Echo on the pins you gave `--trig` and `--echo` (BCM, not physical numbers), the Echo divider |
