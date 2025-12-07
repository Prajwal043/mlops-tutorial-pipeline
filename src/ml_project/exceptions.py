class MLProjectError(Exception):
    """Base exception for ML project."""


class DataNotFoundError(MLProjectError):
    """Raised when the data file is missing."""


class InvalidDataError(MLProjectError):
    """Raised when the loaded data is invalid or missing required columns."""


class ModelNotTrainedError(MLProjectError):
    """Raised when trying to use or save an untrained model."""
