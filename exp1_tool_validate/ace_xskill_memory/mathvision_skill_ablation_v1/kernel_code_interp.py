#!/usr/bin/env python3
"""
kernel_code_interp.py — Lightweight Jupyter kernel code interpreter.

Based on ACE-Skill's code_interpreter.py but simplified for MathVision experiments.
Features:
- Persistent Jupyter kernel (state carries across calls)
- Auto-inject original_image as PIL Image
- Syntax check before execution
- Timeout protection
"""
import ast, atexit, os, re, sys, threading, uuid, json
from pathlib import Path
from PIL import Image
from jupyter_client import BlockingKernelClient, KernelManager


_KERNEL_CLIENTS = {}
_KERNEL_PROCESSES = {}
_LOCK = threading.Lock()


def _cleanup():
    """Clean up all kernels on exit."""
    for kid, kc in _KERNEL_CLIENTS.items():
        try:
            kc.shutdown()
        except:
            pass
    for kid, proc in _KERNEL_PROCESSES.items():
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except:
            pass

atexit.register(_cleanup)


class KernelCodeInterpreter:
    """Stateful Jupyter kernel code interpreter with image pre-loading."""

    def __init__(self, work_dir=None, timeout=30):
        self.work_dir = work_dir or f"/tmp/mathvision_kernel_{uuid.uuid4().hex[:8]}"
        self.timeout = timeout
        self.kernel_id = None
        self.kc = None
        self.tool_image_count = 0

        os.makedirs(self.work_dir, exist_ok=True)

    def start(self):
        """Start a Jupyter kernel."""
        km = KernelManager(kernel_name='python3')
        km.start_kernel(cwd=self.work_dir)
        self.kernel_id = km.kernel_id

        kc = km.client()
        kc.start_channels()
        kc.wait_for_ready(timeout=15)

        self._km = km
        self.kc = kc
        self._install_packages()

    def _install_packages(self):
        """Pre-import common packages."""
        init_code = """
import numpy as np
from PIL import Image
import cv2
import json
"""
        self._execute(init_code)

    def load_image(self, img: Image.Image, var_name="original_image"):
        """Load a PIL Image into the kernel as a variable."""
        path = os.path.join(self.work_dir, f"{var_name}.png")
        img.save(path)
        code = f"""{var_name} = Image.open('{path}')
import numpy as np
{var_name}_array = np.array({var_name})"""
        result = self._execute(code)
        return result

    def execute(self, code):
        """Execute code in the kernel. Returns output string."""
        # Syntax check
        try:
            ast.parse(code)
        except SyntaxError as e:
            return f"SyntaxError: {e}"

        return self._execute(code)

    def _execute(self, code, timeout=None):
        """Low-level execution with timeout."""
        timeout = timeout or self.timeout
        msg_id = self.kc.execute(code)

        result_parts = []
        image_outputs = []

        try:
            while True:
                try:
                    msg = self.kc.get_iopub_msg(timeout=timeout)
                except:
                    return "ERROR: Execution timed out"

                msg_type = msg.get("msg_type", "")
                content = msg.get("content", {})

                if msg_type == "stream":
                    text = content.get("text", "")
                    result_parts.append(text)
                elif msg_type == "execute_result":
                    data = content.get("data", {})
                    text = data.get("text/plain", "")
                    if text:
                        result_parts.append(text)
                    # Check for image output
                    if "image/png" in data:
                        self.tool_image_count += 1
                        img_name = f"tool_image_{self.tool_image_count}.png"
                        import base64
                        img_data = base64.b64decode(data["image/png"])
                        img_path = os.path.join(self.work_dir, img_name)
                        with open(img_path, "wb") as f:
                            f.write(img_data)
                        image_outputs.append(img_name)
                elif msg_type == "error":
                    traceback_list = content.get("traceback", [])
                    err_text = "\n".join(traceback_list)
                    # Clean ANSI codes
                    err_text = re.sub(r'\x1b\[[0-9;]*m', '', err_text)
                    result_parts.append(f"ERROR:\n{err_text}")
                elif msg_type == "status":
                    if content.get("execution_state") == "idle":
                        break

        except Exception as e:
            return f"ERROR: {e}"

        output = "\n".join(result_parts)
        if len(output) > 5000:
            output = output[:5000] + "\n... (truncated)"

        if image_outputs:
            output += f"\n[Generated images: {', '.join(image_outputs)}]"

        return output.strip() if output.strip() else "(no output)"

    def shutdown(self):
        """Shutdown the kernel."""
        try:
            if self.kc:
                self.kc.shutdown()
            if hasattr(self, '_km'):
                self._km.shutdown_kernel(now=True)
        except:
            pass
