#include "pcl/point_cloud.h"
#include "pcl/point_types.h"
#include "ros/ros.h"
#include "std_msgs/String.h"
#include "pcl/filters/voxel_grid.h"
#include "pcl/io/pcd_io.h"

typedef pcl::PointXYZI PointI;

void testvoxelfilter(pcl::PointCloud<PointI>::Ptr &inputcloud,
                    pcl::PointCloud<PointI>::Ptr &outputcloud,
                    float leaf)
{
    ROS_INFO("inputcloud size:%zu\n",inputcloud->size());
    pcl::VoxelGrid<PointI>::Ptr voxel_filter(new pcl::VoxelGrid<PointI>);
    voxel_filter->setInputCloud(inputcloud);
    voxel_filter->setLeafSize(leaf,leaf,leaf);
    voxel_filter->filter(*outputcloud);
    ROS_INFO("outputcloud size:%zu\n",outputcloud->size());
    pcl::io::savePCDFile("test.pcd",*outputcloud);
}

int main(int argc, char *argv[])
{
    ros::init(argc,argv,"testvoxel");
    ros::NodeHandle nh;
    pcl::PointCloud<PointI>::Ptr inputcloud(new pcl::PointCloud<PointI>);
    pcl::PointCloud<PointI>::Ptr outputcloud(new pcl::PointCloud<PointI>);

    if (pcl::io::loadPCDFile("/home/whj/ch_files/auto_driver/map/lio_sam_map/GlobalMap.pcd",*inputcloud)==-1)
    {
        ROS_INFO("CAN NOT TO LOAD THE PCD FILE!");
        return 0;
    }
    
    float leaf=0.1;
    testvoxelfilter(inputcloud,outputcloud,leaf);
    return 0;
}
