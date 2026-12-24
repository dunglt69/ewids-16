# Security and privacy

**Receive only where you are allowed to.** The firmware puts the radio in promiscuous mode. It never transmits: scans are passive and the board never joins a network. Laws on receiving the radio traffic of others differ between countries.

**What is read.** The parser reads frame headers, the network description in management frames, and the key field of EAPOL handshakes. User data is not read. Frames of other networks are dropped before any feature is computed. A scan lists the names of all networks in reach on the serial port.

**What is stored on the board.** Flash holds the name and the channel of the protected network, the learned model, and 32-bit hashes of the addresses of its access points. A hash is a pseudonym. Anyone who has a list of addresses can test which one fits. The alarm log holds times, scores, causes and the channel, but no name and no address. Erase the flash before you give the board away: `python -m esptool --chip esp32s3 -p PORT erase_flash`.

**The console.** `web/index.html` runs in your browser and talks to the board over USB. Its content security policy forbids every network request. The browser remembers whether names are hidden, and when the network was learned. The button with the eye hides network names, for example before a screenshot.

**Recordings.** `tools/record_device.py` and `tools/check_board.py` write only the messages of EWIDS-16 to their logs and remove the network names. A terminal program also shows the messages of ESP-IDF, which contain the hardware address of the board. `tools/record_frames.py` writes hashes of all addresses and names on a channel. Treat such a file as private.

**The serial port has no password.** Anyone who can plug in a cable can choose another network, start to learn, mute the buzzer or read the alarm log. Keep the board in a place that you control.

**An attacker can disturb the learning.** Windows with a flood or with constant joining and leaving are left out. A copy of the network that is on air during this time is stored as a second access point and raises no alarm later. The console warns when several access points use one name and shows their number after learning. If the number is higher than you expect, switch the unknown access point off or move, and learn again.

**An alarm is no proof of an attack, and silence is no proof of safety.** Check the access point and its logs before you act. The board does not hear the 5 GHz and 6 GHz bands, and it is away from its channel for about 12% of the time.

Report a vulnerability through GitHub's private reporting on this repository, with the version, the board and a synthetic example. Do not attach recordings of real networks.
