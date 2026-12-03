import json
import os
from pathlib import Path
import subprocess

from lfx.base.models.unified_models import get_llm
from lfx.components.input_output.chat_output import ChatOutput as BaseChatOutputComponent
from lfx.io import StrInput
from lfx.schema.image import get_file_paths


class ChatOutput(BaseChatOutputComponent):
    display_name = "Compare Photos and Reply"
    description = "Compare two attached photos with OpenCV and explain the result with local Qwen."
    minimized = False

    inputs = [
        *BaseChatOutputComponent.inputs,
        StrInput(name="instructions", display_name="Instructions", value=(
            "Explain the verdict in one short sentence. Call the score a similarity score. "
            "Mention face numbers only when a pair is present. Use the supplied result."
        )),
        StrInput(name="project_folder", display_name="Project Folder", value="", advanced=True),
        StrInput(name="ollama_model", display_name="Ollama Model", value="qwen3-ey:latest", advanced=True),
    ]

    def convert_to_string(self) -> str:
        message = self.input_value
        if len(message.files or []) != 2:
            return "Attach exactly two photos to the same message."
        if not self.project_folder:
            return "Set Project Folder to the folder containing Face_comparision and models."

        project = Path(self.project_folder)
        python = project / ".venv" / "Scripts" / "python.exe"
        if not python.is_file():
            python = project / ".venv" / "bin" / "python"
        script = project / "Face_comparision" / "compare_for_langflow.py"
        paths = get_file_paths(message.files)
        from lfx.services.deps import get_storage_service
        storage = get_storage_service()
        cache = Path(storage.data_dir) / f"flow-{self.graph.flow_id}"
        desktop_cache = Path(os.environ.get("APPDATA", "")) / "com.LangflowDesktop" / "cache" / cache.name
        folders = [folder for folder in (cache, desktop_cache) if folder.is_dir()]
        uploads = [next((folder / Path(path).name for folder in folders
                         if (folder / Path(path).name).is_file()), cache / Path(path).name)
                   for path in paths]
        if len(uploads) != 2 or not all(path.is_file() for path in uploads):
            return "The two attachments could not be opened. Try uploading them again."

        process = subprocess.run(
            [str(python), "-B", str(script), *(str(path) for path in uploads)],
            cwd=project, capture_output=True, encoding="utf-8", errors="replace", timeout=90,
        )
        if process.returncode:
            return "OpenCV could not complete the comparison. Check the project folder and models."

        result = json.loads(process.stdout)
        model = get_llm(
            model=[{"name": self.ollama_model, "provider": "Ollama"}],
            user_id=self.user_id, temperature=0,
            ollama_base_url="http://127.0.0.1:11434", overrides={"reasoning": False},
        )
        prompt = f"{self.instructions}\nOpenCV result: {json.dumps(result)}\nMessage: {message.text}"
        return model.invoke(prompt).content
