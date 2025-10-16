from langchain.tools import BaseTool
from functions import image_caption, object_detection  # Assuming these functions exist in functions.py


class ImageCaptionTool(BaseTool):
    name = "ImageCaptionTool"
    description = "Generates a caption for a given image."

    def _run(self, image_path: str) -> str:
        """
        Run the tool to generate an image caption.
        
        Args:
            image_path (str): Path to the image file.
        
        Returns:
            str: Generated caption for the image.
        """
        return image_caption(image_path)

    async def _arun(self, image_path: str) -> str:
        """
        Asynchronous version of the tool.
        
        Args:
            image_path (str): Path to the image file.
        
        Returns:
            str: Generated caption for the image.
        """
        return image_caption(image_path)


class ObjectDetectionTool(BaseTool):
    name = "ObjectDetectionTool"
    description = "Detects objects in a given image."

    def _run(self, image_path: str) -> list:
        """
        Run the tool to detect objects in an image.
        
        Args:
            image_path (str): Path to the image file.
        
        Returns:
            list: List of detected objects.
        """
        return object_detection(image_path)

    async def _arun(self, image_path: str) -> list:
        """
        Asynchronous version of the tool.
        
        Args:
            image_path (str): Path to the image file.
        
        Returns:
            list: List of detected objects.
        """
        return object_detection(image_path)