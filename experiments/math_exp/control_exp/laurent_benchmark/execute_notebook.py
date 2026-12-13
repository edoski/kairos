"""Execute the data-derived report cells on the local Python kernel without opening sockets."""

import os
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat


def main():
    path = Path(__file__).with_name("benchmark_laurent.ipynb")
    notebook = nbformat.read(path, as_version=4)
    with TemporaryDirectory() as directory:
        os.environ.setdefault("IPYTHONDIR", directory)
        from IPython.core.interactiveshell import InteractiveShell
        from IPython.utils.capture import capture_output
        from traitlets.config import Config

        config = Config()
        config.HistoryManager.enabled = False
        shell = InteractiveShell.instance(config=config)
        for i, cell in enumerate((c for c in notebook.cells if c.cell_type == "code"), 1):
            with capture_output() as captured:
                result = shell.run_cell(cell.source, store_history=False)
            result.raise_error()
            cell.outputs = [
                nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata)
                for item in captured.outputs
            ]
            for name in ("stdout", "stderr"):
                if content := getattr(captured, name):
                    cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=content))
            cell.execution_count = i
    nbformat.validate(notebook)
    staged = path.with_suffix(".tmp")
    nbformat.write(notebook, staged)
    staged.replace(path)


if __name__ == "__main__":
    main()
