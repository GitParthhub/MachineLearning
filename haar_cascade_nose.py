import cv2
img=cv2.imread("face.jpeg")
face_cascade=cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
nose_cascade=cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_mcs_nose.xml")
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
faces=face_cascade.detectMultiScale(gray,scaleFactor=1.1,minNeighbors=5)
for(x,y,w,h) in faces:
    cv2.rectangle(img,(x,y),(x+w,y+h),(255,0,0),2)
    roi_gray=gray[y:y+h,x:x+w]
    roi_color=img[y:y+h,x:x+w]
    nose=nose_cascade.detectMultiScale(roi_gray)
    for(nx,ny,nw,nh) in nose:
        cv2.rectangle(roi_color,(nx,ny),(nx+nw,ny+nh),(0,255,0),2)
cv2.imshow("Nose detection",img)
cv2.waitKey(0)
cv2.destroyAllWindows()