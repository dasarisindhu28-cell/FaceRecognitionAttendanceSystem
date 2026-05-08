import tkinter as tk
from tkinter import ttk, messagebox
import cv2
import os
import csv
import numpy as np
from PIL import Image
import pandas as pd
from datetime import datetime

# ---------------- FOLDERS ----------------
folders = ["TrainingImage", "TrainingImageLabel", "StudentDetails", "Attendance"]
for folder in folders:
    os.makedirs(folder, exist_ok=True)

window = tk.Tk()
window.geometry("1366x768")
window.title("Face Recognition Attendance System")
window.configure(bg="#1f3b08")


# ---------------- CLOCK ----------------
def update_clock():
    now = datetime.now().strftime("%d-%m-%Y   %H:%M:%S")
    clock_label.config(text=now)
    clock_label.after(1000, update_clock)


# ---------------- STATUS ----------------
def set_status(msg):
    status_label.config(text=msg)


# ---------------- CLEAR ----------------
def clear_id():
    id_entry.delete(0, tk.END)

def clear_name():
    name_entry.delete(0, tk.END)


# ---------------- COUNT ----------------
def get_reg_count():
    if os.path.exists("StudentDetails/StudentDetails.csv"):
        with open("StudentDetails/StudentDetails.csv") as f:
            return sum(1 for row in f)
    return 0

def update_count():
    reg_label.config(text=f"Total Registrations : {get_reg_count()}")


# ---------------- LOAD USERS ----------------
def load_users():
    users_table.delete(*users_table.get_children())

    if os.path.exists("StudentDetails/StudentDetails.csv"):
        df = pd.read_csv("StudentDetails/StudentDetails.csv", header=None)
        for _, row in df.iterrows():
            users_table.insert("", "end", values=(row[0], row[1]))


# ---------------- DELETE USER ----------------
def delete_user():
    Id = id_entry.get()

    if Id == "":
        return

    df = pd.read_csv("StudentDetails/StudentDetails.csv", header=None)
    df = df[df[0] != int(Id)]
    df.to_csv("StudentDetails/StudentDetails.csv", index=False, header=False)

    load_users()
    update_count()
    messagebox.showinfo("Success", "User Deleted")


# ---------------- TAKE IMAGES ----------------
def TakeImages():
    Id = id_entry.get()
    name = name_entry.get()

    if Id == "" or name == "":
        messagebox.showerror("Error", "Enter ID and Name")
        return

    if os.path.exists("StudentDetails/StudentDetails.csv"):
        df = pd.read_csv("StudentDetails/StudentDetails.csv", header=None)
        if int(Id) in df[0].values:
            messagebox.showerror("Error", "User Already Registered")
            return

    cam = cv2.VideoCapture(0)

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    sampleNum = 0
    set_status("Capturing Images...")

    while True:
        ret, img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        h, w = img.shape[:2]

        cv2.rectangle(img, (w//3, h//4), (2*w//3, 3*h//4), (255,255,0), 2)
        cv2.putText(img, "Place Face Inside Box",
                    (w//3, h//4-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,0), 2)

        faces = detector.detectMultiScale(gray, 1.1, 4)

        for (x,y,fw,fh) in faces:
            cv2.rectangle(img,(x,y),(x+fw,y+fh),(0,255,0),3)

            sampleNum += 1

            cv2.imwrite(
                f"TrainingImage/{name}.{Id}.{sampleNum}.jpg",
                gray[y:y+fh, x:x+fw]
            )

            cv2.putText(img,f"Capturing {sampleNum}/60",
                        (30,40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,(0,255,0),2)

        cv2.imshow("Register Face", img)

        if cv2.waitKey(1) == ord('q') or sampleNum >= 60:
            break

    cam.release()
    cv2.destroyAllWindows()

    if sampleNum > 0:
        with open("StudentDetails/StudentDetails.csv",'a+',newline='') as f:
            csv.writer(f).writerow([int(Id), name])

        load_users()
        update_count()
        set_status("Images Captured")
        messagebox.showinfo("Success","Images Captured Successfully")


# ---------------- TRAIN ----------------
def TrainImages():
    recognizer = cv2.face.LBPHFaceRecognizer_create()

    faces, Ids = getImagesAndLabels("TrainingImage")

    recognizer.train(faces, np.array(Ids))
    recognizer.save("TrainingImageLabel/Trainner.yml")

    set_status("Profile Saved")
    messagebox.showinfo("Success","Profile Saved Successfully")


def getImagesAndLabels(path):
    imagePaths = [os.path.join(path,f) for f in os.listdir(path)]

    faces=[]
    Ids=[]

    for imagePath in imagePaths:
        pilImage=Image.open(imagePath).convert('L')
        imageNp=np.array(pilImage,'uint8')

        Id=int(os.path.split(imagePath)[-1].split(".")[1])

        faces.append(imageNp)
        Ids.append(Id)

    return faces,Ids


# ---------------- ATTENDANCE ----------------
def TrackImages():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read("TrainingImageLabel/Trainner.yml")

    faceCascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    df = pd.read_csv("StudentDetails/StudentDetails.csv", header=None)

    cam = cv2.VideoCapture(0)

    date = datetime.now().strftime('%d-%m-%Y')
    attendance_file = f"Attendance/Attendance_{date}.csv"

    existing_ids = []

    if os.path.exists(attendance_file):
        att_df = pd.read_csv(attendance_file, header=None)
        existing_ids = att_df[0].tolist()

    while True:
        ret, img = cam.read()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = faceCascade.detectMultiScale(gray,1.1,4)

        for (x,y,w,h) in faces:
            cv2.rectangle(img,(x,y),(x+w,y+h),(0,0,255),3)

            Id, conf = recognizer.predict(gray[y:y+h,x:x+w])

            if conf < 60:
                name = df.loc[df[0]==Id][1].values[0]

                if Id in existing_ids:
                    cam.release()
                    cv2.destroyAllWindows()
                    messagebox.showwarning("Warning","Attendance Already Marked Today")
                    return

                timeStamp = datetime.now().strftime('%H:%M:%S')

                tree.insert("", "end", values=(Id,name,date,timeStamp))

                with open(attendance_file,'a+',newline='') as f:
                    csv.writer(f).writerow([Id,name,date,timeStamp])

                cam.release()
                cv2.destroyAllWindows()

                set_status("Attendance Marked")
                messagebox.showinfo("Success","Attendance Taken Successfully")
                return

        cv2.imshow("Attendance", img)

        if cv2.waitKey(1)==ord('q'):
            break

    cam.release()
    cv2.destroyAllWindows()
    messagebox.showerror("Error","No User Found")


# ---------------- TITLE ----------------
tk.Label(window,
         text="FACE RECOGNITION BASED ATTENDANCE MONITORING SYSTEM",
         bg="#1f3b08",
         fg="white",
         font=("Arial",24,"bold")).pack(pady=10)

clock_label = tk.Label(window,bg="#1f3b08",fg="yellow",font=("Arial",16,"bold"))
clock_label.pack()
update_clock()


# ---------------- LEFT PANEL ----------------
left = tk.Frame(window,bg="#d7b3ff",width=600,height=550)
left.place(x=80,y=150)

tk.Label(left,text="Already Registered",
         bg="#00e6e6",
         font=("Arial",18,"bold")).pack(fill="x")

tk.Button(left,text="Take Attendance",
          bg="#00cc44",
          fg="white",
          font=("Arial",16,"bold"),
          width=25,
          command=TrackImages).pack(pady=20)

columns=("ID","NAME","DATE","TIME")
tree=ttk.Treeview(left,columns=columns,show="headings",height=15)

for col in columns:
    tree.heading(col,text=col)
    tree.column(col,width=130)

tree.pack(pady=10)


# ---------------- RIGHT PANEL ----------------
right = tk.Frame(window,bg="#d7b3ff",width=600,height=550)
right.place(x=700,y=150)

tk.Label(right,text="New Registration",
         bg="#00e6e6",
         font=("Arial",18,"bold")).pack(fill="x")

tk.Label(right,text="Enter ID",bg="#d7b3ff",font=("Arial",14)).pack(pady=5)
id_entry=tk.Entry(right,width=35,font=("Arial",12))
id_entry.pack()

tk.Button(right,text="Clear",bg="orange",command=clear_id).pack(pady=5)

tk.Label(right,text="Enter Name",bg="#d7b3ff",font=("Arial",14)).pack(pady=5)
name_entry=tk.Entry(right,width=35,font=("Arial",12))
name_entry.pack()

tk.Button(right,text="Clear",bg="orange",command=clear_name).pack(pady=5)

tk.Button(right,text="Take Images",bg="#6600cc",fg="white",
          font=("Arial",14,"bold"),width=25,command=TakeImages).pack(pady=8)

tk.Button(right,text="Save Profile",bg="#6600cc",fg="white",
          font=("Arial",14,"bold"),width=25,command=TrainImages).pack(pady=8)

tk.Button(right,text="Delete User",bg="red",fg="white",
          font=("Arial",14,"bold"),width=25,command=delete_user).pack(pady=8)

reg_label=tk.Label(right,bg="#d7b3ff",font=("Arial",16,"bold"))
reg_label.pack(pady=10)

users_table=ttk.Treeview(right,columns=("ID","NAME"),show="headings",height=8)
users_table.heading("ID",text="ID")
users_table.heading("NAME",text="NAME")
users_table.pack()


# ---------------- STATUS ----------------
status_label=tk.Label(window,
                      text="System Ready",
                      bg="#1f3b08",
                      fg="white",
                      font=("Arial",16,"bold"))
status_label.pack(side="bottom", pady=10)

update_count()
load_users()

window.mainloop()