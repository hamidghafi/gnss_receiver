from math import frexp


SV = {
   1: [2,6],
   2: [3,7],
   3: [4,8],
   4: [5,9],
   5: [1,9],
   6: [2,10],
   7: [1,8],
   8: [2,9],
   9: [3,10],
  10: [2,3],
  11: [3,4],
  12: [5,6],
  13: [6,7],
  14: [7,8],
  15: [8,9],
  16: [9,10],
  17: [1,4],
  18: [2,5],
  19: [3,6],
  20: [4,7],
  21: [5,8],
  22: [6,9],
  23: [1,3],
  24: [4,6],
  25: [5,7],
  26: [6,8],
  27: [7,9],
  28: [8,10],
  29: [1,6],
  30: [2,7],
  31: [3,8],
  32: [4,9],
}
fSample = 5e6
integrationTime = 1e-3
acquisitionTime = 10e-3
throwAwaySamples =50e6

f0L1 = 1575.42e6
chipRate = 1023e3
bitRate = 50
# acqisition parameters
maxDoppFreq = 5000
maxCodeDelay = 1e-3
deltaF = 50
deltaT = 1/(fSample)# 1/fSample later maybe ignored
C = 300e6

maxOfIteration = 10
acqPowerIndicator = 0.1
hardAcq = 0 # 1 if the acquistion search is required ofr all satellites
calibration = 1 # 1 if the calibration is required

# sdr params
frx = 1575.42e6
ftx = 1575.42e6
outPath = '/home/ekf-wkt/work/gnssreceiver/phasedArray/rawdata/24.2.2024Test1/' # path to write files when recording
#inPath = '/media/hkg/Elements/nawascanMessung/23_4_2025_Testwithjammer1and1and1and2and3/'
inPath = '/media/digital/Elements/30_07_2025Test/Test11/20250730_022642'

#inPath = '/mnt/A9Test09_07_2025/9/' 
#inPath = '/home/hkg/nawascan/bladeSDR/codes/raw_data/20250730_022642' 
ifGain = 32
baseBandGain = 48
preamp = 1
synchFlag = 1 # 1 if recordings is to wait for synch signal
antPower = 1

#recording paramters

rxmode = 'realtime' # (fileRecording, realtime)
txmode = 'file' # (CW, file)
txgain = '1'
recTime = 2 # in minutes
rxBuffer = '2000000' # number of samples saved in buffer for rx SDRs
txBuffer = '2000000' # number of samples saved in buffer for tx SDR
chunkIndex = 51200 # number of bytes read in each iteration

# beamforming paramters
thetaStep = 1# degree
phiStep = 1#degree
