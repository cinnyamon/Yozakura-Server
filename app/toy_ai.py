import asyncio
import json
import random
import time
import uuid
from collections import deque

import httpx
from openai import AsyncOpenAI

from app.characters import DEFAULT_CHARACTER, get_character
from app.db import ChatDatabase
from app.settings import Settings

TOYCTL = "/usr/local/bin/toyctl"


def _cmd_str(action):
    return " ".join(["sudo", "-n", TOYCTL, action])


def preview_commands(name, args, actions):
    """The exact shell commands a tool call will run (for display)."""
    if not isinstance(args, dict):
        return []
    if name == "motor" and args.get("action") in actions:
        return [_cmd_str(args["action"])]
    if name == "motor_pattern":
        steps = [s for s in (args.get("steps") or []) if s in actions]
        return [_cmd_str(s) for s in dict.fromkeys(steps + ["off"])]
    return []


class ChatSession:
    """One independent conversation: its own character, temperature and history.
    Several of these live side by side inside a single ToyAI engine.
    When a database is attached, every change is persisted to SQLite."""

    def __init__(self, chat_id, character_id=None, db=None):
        self.chat_id = chat_id
        self.db = db
        self.character = get_character(character_id or DEFAULT_CHARACTER)
        self.temperature = self.character.temperature
        self.messages = [{"role": "system", "content": self.character.system_prompt}]
        self.title = None
        self.created_at = time.time()
        self.updated_at = self.created_at

    def append(self, message):
        """Append to the in-memory transcript and persist it."""
        self.messages.append(message)
        if self.db:
            self.db.append_message(self.chat_id, message)

    def reset(self):
        self.messages = [{"role": "system", "content": self.character.system_prompt}]
        if self.db:
            self.db.clear_messages(self.chat_id)

    def set_character(self, character_id):
        """Swap persona and wipe this chat's history. Raises KeyError for unknown ids."""
        self.character = get_character(character_id)
        self.temperature = self.character.temperature
        self.reset()
        if self.db:
            self.db.update_chat(self.chat_id, character_id=self.character.id)

    def touch(self, title=None):
        self.updated_at = time.time()
        new_title = None
        if title and not self.title:
            self.title = " ".join(title.split())[:48]
            new_title = self.title
        if self.db:
            self.db.update_chat(self.chat_id, title=new_title, updated_at=self.updated_at)

    def info(self):
        c = self.character
        return {
            "id": self.chat_id,
            "title": self.title,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "character": {"id": c.id, "name": c.name, "description": c.description,
                          "avatar": c.avatar, "greeting": c.greeting},
        }

    def history(self, actions):
        """Convert the OpenAI-format transcript into UI bubbles (user/assistant/tool)."""
        results = {m["tool_call_id"]: m.get("content")
                   for m in self.messages if m.get("role") == "tool"}
        out = []
        for m in self.messages:
            role = m.get("role")
            if role == "system":
                continue
            if role == "user":
                out.append({"role": "user", "content": m.get("content") or ""})
            elif role == "assistant":
                if m.get("content"):
                    out.append({"role": "assistant", "content": m["content"]})
                for tc in m.get("tool_calls") or []:
                    fn = tc.get("function", {})
                    raw = fn.get("arguments") or ""
                    try:
                        args = json.loads(raw)
                    except json.JSONDecodeError:
                        args = {}
                    out.append({"role": "tool", "toolId": tc.get("id"), "name": fn.get("name"),
                                "args": raw, "commands": preview_commands(fn.get("name"), args, actions),
                                "result": results.get(tc.get("id"))})
        return out


class ToyAI:
    """Shared engine: model client, tools, motor control, and a pool of ChatSessions."""

    def __init__(self, settings=None, character=None, db=None):
        self.settings = settings or Settings()
        self.base_url = self.settings.base_url.rstrip("/")
        self.client = AsyncOpenAI(base_url=self.base_url,
                                  api_key=self.settings.api_key or "not-needed")
        self.model = self.settings.model  # None = auto-detect whatever the server has loaded

        self.actions = ["speed1", "speed2", "speed3", "off",
                        "pattern4", "pattern5", "pattern6",
                        "pattern7", "pattern8", "pattern9"]
        # Generic LoveSpouse-family vocabulary: nine vibration modes,
        # five suction levels, heat on/off, plus the universal stop. These toys
        # are driven from the phone over its own BLE, never from toyctl.
        self.lovespouse_actions = ([f"v{i}" for i in range(1, 10)] +
                              [f"s{i}" for i in range(1, 6)] +
                              ["heat_on", "heat_off", "off"])
        self.min_interval = 0.25          # floor so sudo isn't hammered
        self.max_interval = float("inf")
        self.max_duration = 600.0         # hard cap on any pattern (seconds)

        self.stop_event = asyncio.Event()
        self.pattern_task = None
        self.timeline_task = None         # dashboard: played-back drawn sequence
        self.lock = asyncio.Lock()        # one chat turn at a time (single motor)
        self.command_log = deque(maxlen=200)

        # Chat sessions — each chat is independent (own character + history),
        # persisted in SQLite so they survive restarts.
        self.db = db if db is not None else ChatDatabase()
        self.sessions = {}
        self.active_chat_id = None
        self._load_sessions()
        if character:  # convenience for tests/scripts
            self.create_chat(character)

    def _load_sessions(self):
        """Rebuild in-memory sessions from the database at startup."""
        for row in self.db.list_chats():
            try:
                session = ChatSession(row["id"], row["character_id"], db=self.db)
            except KeyError:
                # Character was removed from characters.py — fall back to the default.
                session = ChatSession(row["id"], DEFAULT_CHARACTER, db=self.db)
                self.db.update_chat(row["id"], character_id=session.character.id)
            session.messages.extend(self.db.load_messages(row["id"]))
            session.title = row["title"]
            session.created_at = row["created_at"]
            session.updated_at = row["updated_at"]
            self.sessions[row["id"]] = session
        if self.sessions:
            newest = max(self.sessions.values(), key=lambda s: s.updated_at)
            self.active_chat_id = newest.chat_id

        self.tools = self._build_tools(self.actions, lovespouse=False)

    def _build_tools(self, actions, lovespouse: bool):
        """The two motor tool schemas for one device vocabulary."""
        if lovespouse:
            action_hint = ("v1 to v9 are vibration modes (1 gentle to 9 intense), "
                           "s1 to s5 are suction levels (1 soft to 5 strong), "
                           "heat_on/heat_off control the heater, off stops the toy.")
            example = "{\"action\": \"v3\"}"
        else:
            action_hint = ("speed1/2/3 are fixed speeds, off stops the toy, "
                           "pattern4-9 are stronger/irregular app patterns. Nothing else is accepted.")
            example = "{\"action\": \"speed2\"}"
        return [
            {"type": "function", "function": {
                "name": "motor",
                "description": "Set the motor to one fixed speed or turn it off. "
                               "Use this for a single immediate change (start, stop, or one specific speed). "
                               f"Example arguments: {example}",
                "parameters": {"type": "object",
                               "properties": {
                                   "action": {
                                       "type": "string",
                                       "enum": actions,
                                       "description": f"Must be exactly one of: {', '.join(actions)}. " + action_hint}},
                               "required": ["action"],
                               "additionalProperties": False}}},
            {"type": "function", "function": {
                "name": "motor_pattern",
                "description": "Cycle through a list of motor states repeatedly (e.g. alternate speed1 and speed3), "
                               "then automatically stop. Use this whenever the motor should change more than once. "
                               "Example arguments: {\"steps\": [\"speed1\", \"speed3\"], \"interval_seconds\": 2.5, "
                               "\"duration_seconds\": 180, \"random_order\": false}",
                "parameters": {"type": "object",
                               "properties": {
                                   "steps": {
                                       "type": "array",
                                       "items": {"type": "string", "enum": actions},
                                       "description": f"1 or more states, each exactly one of: {', '.join(actions)}. "
                                                      "They are cycled in order (or randomly if random_order is true)."},
                                   "interval_seconds": {
                                       "type": "number",
                                       "description": "How long each step lasts before moving to the next, in seconds. "
                                                      "Must be >= 0.25. Typical values: 0.5 to 30."},
                                   "duration_seconds": {
                                       "type": "number",
                                       "description": "Total time the pattern runs before auto-stopping, in seconds. "
                                                      "Must be between 1 and 600. The user usually wants 120-300."},
                                   "random_order": {
                                       "type": "boolean",
                                       "description": "If true, pick a random step each time instead of cycling in order. Defaults to false."},
                                   "max_interval_seconds": {
                                       "type": "number",
                                       "description": "Optional. If set (> interval_seconds), each wait is a random value between "
                                                      "interval_seconds and this value, making the pattern feel less mechanical. Must be >= 0.25."}},
                               "required": ["steps", "interval_seconds", "duration_seconds"],
                               "additionalProperties": False}}},
        ]

    # ------------------------------------------------------------------ models
    async def list_models(self):
        """LM Studio's native endpoint reports load state; fall back to /v1/models."""
        root = self.base_url.removesuffix("/v1")
        try:
            async with httpx.AsyncClient(timeout=5) as http:
                r = await http.get(f"{root}/api/v0/models")
                r.raise_for_status()
                data = r.json()["data"]
            return [{"id": m["id"], "state": m.get("state", "unknown"), "type": m.get("type")}
                    for m in data if m.get("type") != "embeddings"]
        except Exception:
            resp = await self.client.models.list()
            return [{"id": m.id, "state": "unknown", "type": None} for m in resp.data]

    async def detect_loaded_model(self):
        models = await self.list_models()
        loaded = [m["id"] for m in models if m["state"] == "loaded"]
        return loaded[0] if loaded else (models[0]["id"] if models else None)

    async def _ensure_model(self):
        if not self.model:
            self.model = await self.detect_loaded_model()
        if not self.model:
            raise RuntimeError("No model found on the configured server. Load one first.")

    # ---------------------------------------------------------------- commands
    @staticmethod
    def _cmd_argv(action):
        return ["sudo", "-n", TOYCTL, action]

    def _cmd_str(self, action):
        return " ".join(self._cmd_argv(action))

    async def _run_cmd(self, action):
        argv = self._cmd_argv(action)
        entry = {"time": time.strftime("%H:%M:%S"), "command": " ".join(argv),
                 "result": None, "returncode": None}
        self.command_log.append(entry)
        try:
            proc = await asyncio.create_subprocess_exec(
                *argv,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10)
            entry["returncode"] = proc.returncode
            out, err = stdout.decode().strip(), stderr.decode().strip()
            if proc.returncode != 0:
                if "password" in err.lower():
                    entry["result"] = ("ERROR: sudo demanded a password — the NOPASSWD rule for "
                                       "/usr/local/bin/toyctl is missing or broken. Tell the user "
                                       "to re-add it (see: sudo visudo -f /etc/sudoers.d/toyctl).")
                else:
                    entry["result"] = err or out or f"command failed (exit {proc.returncode})"
            else:
                entry["result"] = out or "ok"
        except asyncio.TimeoutError:
            entry["result"] = "command timed out"
        except Exception as e:
            entry["result"] = str(e)
        return entry["result"]

    # --------------------------------------------------------------- patterns
    async def _stop_pattern(self):
        """Stop any running pattern AND timeline, then clear the stop flag."""
        self.stop_event.set()
        for attr in ("pattern_task", "timeline_task"):
            task = getattr(self, attr)
            if task and not task.done():
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            setattr(self, attr, None)
        self.stop_event.clear()

    async def _pattern_worker(self, steps, interval, duration, randomize, interval_max):
        end = time.time() + duration
        i = 0
        try:
            while not self.stop_event.is_set() and time.time() < end:
                step = random.choice(steps) if randomize else steps[i % len(steps)]
                await self._run_cmd(step)
                i += 1
                wait = random.uniform(interval, interval_max) if interval_max > interval else interval
                try:
                    await asyncio.wait_for(self.stop_event.wait(), timeout=wait)
                    break  # stop requested
                except asyncio.TimeoutError:
                    pass
            await self._run_cmd("off")
        except Exception as e:
            print(f"Pattern worker error: {e}")
        finally:
            self.stop_event.clear()

    async def _start_pattern(self, steps, interval, duration, randomize=False, interval_max=0.0):
        await self._stop_pattern()
        self.stop_event.clear()
        self.pattern_task = asyncio.create_task(
            self._pattern_worker(steps, interval, duration, randomize, interval_max))

    # -------------------------------------------------------------- dashboard
    async def _timeline_worker(self, steps):
        """Play a drawn sequence of {action, ms} steps once, start to finish.
        Aborts immediately (without a final 'off') if a stop is requested —
        whoever stopped us sends the 'off'."""
        try:
            for step in steps:
                if self.stop_event.is_set():
                    return
                await self._run_cmd(step["action"])
                try:
                    await asyncio.wait_for(self.stop_event.wait(),
                                           timeout=step["ms"] / 1000.0)
                    return  # stop requested mid-step
                except asyncio.TimeoutError:
                    pass
            if not self.stop_event.is_set():
                await self._run_cmd("off")   # natural end: leave the toy at rest
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"Timeline worker error: {e}")

    async def run_action(self, action):
        """Dashboard: fire a single motor action immediately, halting anything running."""
        if action not in self.actions:
            raise KeyError(f"Unknown action {action!r}. Valid actions: {', '.join(self.actions)}")
        await self._stop_pattern()
        return await self._run_cmd(action)

    async def run_timeline(self, steps):
        """Dashboard: play back a drawn timeline of {action, ms} steps."""
        if not steps:
            raise ValueError("Timeline is empty — draw something first")
        if len(steps) > 300:
            raise ValueError("Timeline has more than 300 steps; simplify your drawing")
        clean = []
        for s in steps:
            action = s.get("action")
            if action not in self.actions:
                raise ValueError(f"Unknown action {action!r} in timeline. "
                                 f"Valid actions: {', '.join(self.actions)}")
            try:
                ms = float(s.get("ms"))
            except (TypeError, ValueError):
                raise ValueError(f"Invalid duration {s.get('ms')!r}; expected milliseconds as a number")
            if ms != ms or ms in (float("inf"), float("-inf")):
                raise ValueError("Durations must be finite numbers")
            clean.append({"action": action, "ms": max(100.0, min(ms, 30000.0))})
        total = sum(s["ms"] for s in clean)
        if total > 600_000:
            raise ValueError("Timeline is longer than 10 minutes; draw something shorter")
        await self._stop_pattern()
        self.timeline_task = asyncio.create_task(self._timeline_worker(clean))
        return {"steps": len(clean), "total_ms": int(total)}

    def motor_state(self):
        return {
            "actions": self.actions,
            "pattern_running": bool(self.pattern_task and not self.pattern_task.done()),
            "timeline_running": bool(self.timeline_task and not self.timeline_task.done()),
        }

    async def emergency_stop(self):
        await self._stop_pattern()
        return await self._run_cmd("off")

    async def shutdown(self):
        await self.emergency_stop()
        self.db.close()

    # --------------------------------------------------------------- sessions
    def create_chat(self, character_id=None):
        chat_id = uuid.uuid4().hex[:12]
        session = ChatSession(chat_id, character_id, db=self.db)
        self.sessions[chat_id] = session
        self.db.create_chat(chat_id, session.character.id, session.created_at)
        self.active_chat_id = chat_id
        return session

    def get_session(self, chat_id):
        session = self.sessions.get(chat_id)
        if not session:
            raise KeyError(f"Unknown chat {chat_id!r}")
        return session

    def list_chats(self):
        return sorted(self.sessions.values(), key=lambda s: s.updated_at, reverse=True)

    def delete_chat(self, chat_id):
        session = self.sessions.pop(chat_id, None)
        if not session:
            raise KeyError(f"Unknown chat {chat_id!r}")
        self.db.delete_chat(chat_id)
        if self.active_chat_id == chat_id:
            remaining = self.list_chats()
            self.active_chat_id = remaining[0].chat_id if remaining else None

    def reset_chat(self, chat_id):
        session = self.get_session(chat_id)
        session.reset()
        session.updated_at = time.time()

    def apply_settings(self):
        """Rebuild the OpenAI client after base_url/api_key/model changed.
        Model goes back to auto-detect when no explicit model is set."""
        self.base_url = self.settings.base_url.rstrip("/")
        self.client = AsyncOpenAI(base_url=self.base_url,
                                  api_key=self.settings.api_key or "not-needed")
        self.model = self.settings.model

    # ------------------------------------------------------------- tool calls
    @staticmethod
    def _parse_args(raw):
        """Returns (args_dict, error_message). error_message is non-None when the
        model's arguments are unusable; the caller feeds it back so the model can retry."""
        raw = (raw or "").strip()
        if not raw:
            return {}, "No arguments were provided. Retry with a valid JSON object."
        try:
            args = json.loads(raw)
        except json.JSONDecodeError as e:
            return {}, f"Invalid JSON in arguments ({e}). Retry with a valid JSON object, e.g. {{\"action\": \"speed1\"}}."
        if not isinstance(args, dict):
            return {}, "Arguments must be a JSON object, not " + type(args).__name__ + ". Retry."
        return args, None

    @staticmethod
    def _num(value, default):
        try:
            f = float(value)
        except (TypeError, ValueError):
            return default
        return f if (f == f and f not in (float("inf"), float("-inf"))) else default

    async def _handle_call(self, name, raw_args, phone_motor: bool = False,
                           actions=None):
        actions = actions if actions is not None else self.actions
        args, err = self._parse_args(raw_args)
        if err:
            return f"ERROR: {err}"

        if name == "motor":
            action = args.get("action")
            if action not in actions:
                return (f"ERROR: unknown action {action!r}. The 'action' must be exactly one of: "
                        f"{', '.join(actions)}. Retry the motor call with a valid action.")
            if action not in self.actions and not phone_motor:
                return ("ERROR: this device family can only be driven from the phone over its own "
                        "Bluetooth. Ask the user to enable phone motor control in the app.")
            if phone_motor:
                return f"executed on the phone client over Bluetooth: {action}"
            await self._stop_pattern()
            return await self._run_cmd(action)

        if name == "motor_pattern":
            steps = [s for s in (args.get("steps") or []) if s in actions]
            invalid = [s for s in (args.get("steps") or []) if s not in actions]
            if invalid:
                return (f"ERROR: invalid steps {invalid} in motor_pattern. Only {', '.join(actions)} are allowed. "
                        f"Retry with at least 2 valid steps, e.g. [\"speed1\", \"speed3\"].")
            if not steps:
                return ("ERROR: motor_pattern needs at least 1 valid step. "
                        "Retry with e.g. [\"speed1\", \"speed2\", \"speed3\"].")
            interval = self._num(args.get("interval_seconds"), None)
            if interval is None or interval < self.min_interval:
                return (f"ERROR: interval_seconds must be a number >= {self.min_interval} (got {args.get('interval_seconds')!r}). "
                        f"Retry with a valid interval, e.g. 2.5.")
            duration = self._num(args.get("duration_seconds"), None)
            if duration is None or duration < 1 or duration > self.max_duration:
                return (f"ERROR: duration_seconds must be a number between 1 and {int(self.max_duration)} "
                        f"(got {args.get('duration_seconds')!r}). Retry with a valid duration, e.g. 180.")
            interval = min(interval, self.max_interval)
            interval_max = self._num(args.get("max_interval_seconds"), 0.0)
            if interval_max < interval:
                interval_max = 0.0
            if phone_motor:
                return (f"pattern queued on the phone client over Bluetooth: "
                        f"{steps} every {interval}s for {duration}s")
            if any(s not in self.actions for s in steps):
                return ("ERROR: this device family can only be driven from the phone over its own "
                        "Bluetooth. Ask the user to enable phone motor control in the app.")
            await self._start_pattern(steps, interval, duration,
                                      bool(args.get("random_order", False)), interval_max)
            return f"pattern started: {steps} every {interval}s for {duration}s"

        return f"ERROR: unknown tool {name!r}. Available tools: motor, motor_pattern."

    # ------------------------------------------------------------------- chat
    async def chat_stream(self, chat_id: str, user_input: str, model: str = None,
                          phone_motor: bool = False, device: str = None):
        session = self.get_session(chat_id)
        # Device vocabulary: the phone tells us which toy family it drives, so
        # the model speaks that family's action names.
        is_ls = device == "lovespouse"
        actions = self.lovespouse_actions if is_ls else self.actions
        tools = self._build_tools(actions, lovespouse=True) if is_ls else self.tools
        async with self.lock:
            if model and model != "auto":
                self.model = model
            elif model == "auto":
                self.model = None
            await self._ensure_model()

            session.touch()
            session.append({"role": "user", "content": user_input})
            messages = session.messages

            while True:
                stream = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                    temperature=session.temperature,
                    stream=True,
                )

                tool_calls = {}   # index -> {id, name, arguments}
                content = ""

                async for chunk in stream:
                    if not chunk.choices:
                        continue
                    delta = chunk.choices[0].delta

                    for tc in delta.tool_calls or []:
                        slot = tool_calls.setdefault(tc.index, {"id": None, "name": "", "arguments": ""})
                        if tc.id:
                            slot["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                slot["name"] = tc.function.name
                            if tc.function.arguments:
                                slot["arguments"] += tc.function.arguments

                    if delta.content:
                        content += delta.content
                        yield {"type": "text", "content": delta.content}

                if tool_calls:
                    calls = [tool_calls[i] for i in sorted(tool_calls)]
                    for n, c in enumerate(calls):
                        if not c["id"]:
                            c["id"] = f"call_{int(time.time() * 1000)}_{n}"

                    session.append({
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": [{"id": c["id"], "type": "function",
                                        "function": {"name": c["name"], "arguments": c["arguments"]}}
                                       for c in calls],
                    })

                    for c in calls:
                        args, _ = self._parse_args(c["arguments"])
                        yield {"type": "tool", "id": c["id"], "name": c["name"], "args": c["arguments"],
                               "commands": preview_commands(c["name"], args, actions)}
                        result = await self._handle_call(c["name"], c["arguments"], phone_motor, actions)
                        yield {"type": "tool_result", "id": c["id"], "name": c["name"], "result": result}
                        session.append({"role": "tool", "tool_call_id": c["id"], "content": result})

                    continue  # let the model respond to the tool results

                if content:
                    session.append({"role": "assistant", "content": content})
                session.touch()
                break

            yield {"type": "done"}