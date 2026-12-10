import json
import os
from pathlib import Path
import subprocess

from lfx.components.input_output.chat import ChatInput as BaseChatInputComponent
from lfx.schema.message import Message
from lfx.io import StrInput
from lfx.schema.image import get_file_paths
from lfx.services.deps import get_storage_service
from lfx.utils.file_path_security import component_file_access_scopes


class ChatInput(BaseChatInputComponent):
    description = "Take two photo attachments, run OpenCV, and build the prompt for Ollama."
    inputs = [
        *BaseChatInputComponent.inputs,
        StrInput(name="instructions", display_name="Instructions", value=(
            "Explain the verdict in one short sentence. Call the score a similarity score. "
            "Mention face numbers only when a pair is present. Use the supplied result."
        )),
        StrInput(name="project_folder", display_name="Project Folder", value="", advanced=True),
    ]

    async def message_response(self) -> Message:
        message = await super().message_response()
        return Message(text=self.build_comparison_prompt(message))

    def build_comparison_prompt(self, message) -> str:
        if len(message.files or []) != 2:
            raise ValueError("Attach exactly two photos to the same message.")
        if not self.project_folder:
            raise ValueError("Set Project Folder to the folder containing Face_comparision and models.")

        project = Path(self.project_folder)
        python = project / ".venv" / "Scripts" / "python.exe"
        if not python.is_file():
            python = project / ".venv" / "bin" / "python"
        script = project / "Face_comparision" / "compare_for_langflow.py"
        paths = get_file_paths(message.files)
        storage = get_storage_service()
        roots = [Path(storage.data_dir)]
        if os.environ.get("APPDATA"):
            roots.append(Path(os.environ["APPDATA"]) / "com.LangflowDesktop" / "cache")

        flow_id = str(self.graph.flow_id)
        scopes = component_file_access_scopes(self)
        folders = [(root / scope).resolve() for root in roots for scope in scopes]
        uploads = []
        for path in paths:
            path = Path(path)
            scope = f"flow-{flow_id}" if path.parent.name == flow_id else path.parent.name
            candidates = [(root / scope / path.name).resolve() for root in roots if scope in scopes]
            uploaded = next((item for item in candidates
                             if item.parent in folders and item.is_file()), None)
            if uploaded is None:
                raise ValueError("Could not open an attached photo. Reattach both photos in Playground.")
            uploads.append(uploaded)
        if len(uploads) != 2:
            raise ValueError("Attach exactly two photos to the same message.")

        process = subprocess.run(
            [str(python), "-B", str(script), *(str(path) for path in uploads)],
            cwd=project, capture_output=True, encoding="utf-8", errors="replace", timeout=90,
        )
        if process.returncode:
            raise ValueError("OpenCV could not complete the comparison. Check the project folder and models.")

        result = json.loads(process.stdout)
        if result["verdict"] == "unreadable_image":
            raise ValueError("OpenCV could not read one of the photos. Try opening and saving it as JPG or PNG.")
        return f"{self.instructions}\nOpenCV result: {json.dumps(result)}\nMessage: {message.text}"
