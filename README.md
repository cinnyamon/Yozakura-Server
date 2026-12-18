# Yozakura Server

Local AI server for [Yozakura Android](https://github.com/cinnyamon/Yozakura-Android):
serves the character roster and chat history, and bridges to a local model
(LM Studio or llama.cpp).

## Install

```sh
git clone https://github.com/cinnyamon/Yozakura-Server.git
cd Yozakura-Server
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Then point the app at this PC's LAN IP ex: `http://192.168.1.142:8000`.
Not `localhost`: the app runs on your local network, so it needs the PC's address on
the network.

Check what your PC's ip address is on your network:

- Linux: `ip a` or `hostname -I`
- Windows: `ipconfig` (IPv4 Address)
- macOS: `ipconfig getifaddr en0`

The model server defaults to
`http://localhost:8080/v1` (llama.cpp); point it elsewhere with
`settings.json`:

```json
{ "base_url": "http://localhost:1234/v1", "api_key": "", "model": null }
```

Optional, for PC-side toy control: `sudo cp toyctl /usr/local/bin/` plus a
matching sudoers rule. The Android app drives Bluetooth over its own radio;
this is only a server-mode fallback.

GPL-3.0, see [LICENSE](LICENSE).
