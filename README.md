Main process:

-- python FirstRecognition.py ## ship recognition for slices or large-scale SAR image
                              ## add your own weight and data (cannot upload over 25Mb)

-- python ComponentR&MatchingC.py ## component recognition and matching correction
                                  ## add your own weight and data (cannot upload over 25Mb)
                                  ## the location of inprocess files have to be confined

-- python CorrectionTXT.py ## NOT compulsory, renew the correction results to a txt for better comparison
                           ## othre ways to compare, just ignore the step
