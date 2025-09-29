#=========================================================================================
class Job():
    """Represent job to-do in schedule"""

    # def __init__(self, aItineraryName, aItineraryColor, aTaskNumber, aItineraryNumber, aMachineName):
    def __init__(self, aItineraryName, aItineraryColor, aTaskNumber, aItineraryNumber, aMachineName, aDuration,aDueDate):
        self.itinerary = aItineraryName
        self.machine = aMachineName
        self.startTime = 0
        self.duration = aDuration
        self.endTime = 0
        self.colorOfItinerary = aItineraryColor
        self.idOperation = aTaskNumber
        self.idItinerary = aItineraryNumber
        self.completed = False
        self.priority = 1
        self.assignedMachine = ""
        self.completedRatio = 0
        self.due_date = aDueDate
        self.remainingOps = 0

    def exportToDict(self):
        return {
            "itinerary": self.itinerary,
            "colorOfItinerary": self.colorOfItinerary,
            "idOperation": self.idOperation,
            "idItinerary": self.idItinerary,
            "machine": self.machine,
            "duration": self.duration,
            "startTime": self.startTime,
            "endTime": self.endTime,
            "completed": self.completed,
            "priority": self.priority,
            "assignedMachine": self.assignedMachine,
            "completedRatio": self.completedRatio,
            "remainingOps": self.remainingOps,
            "due_date": self.due_date,
        }
        
    

    def __eq__(self, other):
        return self.itinerary == other.itinerary and self.colorOfItinerary == other.colorOfItinerary and self.machine == other.machine and self.duration == other.duration and self.completed == other.completed and self.idOperation == other.idOperation

    def __hash__(self):
        return hash(str(self))

    def __str__(self):
        return "Job" + str(self.idItinerary) + "_" + str(self.idOperation) + " Machine:" + self.machine + "Duration: " + str(self.duration)

    def getTupleStartAndDuration(self):
        return (self.startTime, self.duration)

    def getEndTime(self):
        self.endTime = self.startTime + self.duration
        return self.endTime


