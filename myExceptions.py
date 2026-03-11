class antennaArrayError(Exception):
    '''Base class for all application specific exceptions.'''
    pass


class sateliteError(antennaArrayError):
    '''Raised if errors in satelite class hapens.
    
    '''

    def __init__(self, message) -> None:
        self.message = message
class sourceError(antennaArrayError):
    '''Raised if errors in source stream of data class hapens.
    
    '''

    def __init__(self, message) -> None:
        self.message = message

class AFError(antennaArrayError):
    '''Raised if errors if beamforming (array factor) has a problem.
    
    '''

    def __init__(self, message) -> None:
        self.message = message


class sdrError(antennaArrayError):
    '''Raised if errors in sdra class hapens.
    
    '''

    def __init__(self, message) -> None:
        self.message = message

